#!/usr/bin/env python3
# ==============================================================================
# SeeKR PIPELINE - VERSION 9.2 - THE COMPLETE EDITION
# ==============================================================================

import sys
import os
import gzip
import re
import math
import datetime
import subprocess
import shutil
import gc
import pickle
import json
import sqlite3
import tempfile
import time
from collections import Counter
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from Bio import AlignIO, Phylo
from Bio.Seq import Seq
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D

# ==============================================================================
# 0. SUPPRESS NETWORKX WARNING (fix für dein Problem!)
# ==============================================================================
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="networkx")
warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# 1. SPECIES MAPPING & TAXONOMY
# ==============================================================================

def load_species_names(txt_file):
    names = {}
    try:
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    names[parts[0]] = parts[1]
    except FileNotFoundError:
        print(f"[WARN] {txt_file} not found")
    return names

SPECIES_NAMES = load_species_names('vgp-577way-v1-scinames.txt')
SCINAME_TO_GCA = {v: k for k, v in SPECIES_NAMES.items()}

NWK_TREE_FILE = 'vgp-577way-v1.nwk'

GROUP_COLORS = {
    'Reference': '#d73027',
    'Passerine': '#2166ac',
    'Non-Passerine Aves': '#74add1',
    'Mammal': '#f46d43',
    'Reptile': '#1a9850',
    'Outgroup': '#762a83',
    'Unclassified': '#aaaaaa'
}
GROUP_ORDER = list(GROUP_COLORS.keys())

COPY_TYPE_COLORS = {
    'GRC': '#d73027',
    'Somatic': '#2166ac',
    'Outgroup': '#762a83',
    'Other': '#aaaaaa',
}

AVIAN_GROUPS = {'Reference', 'Passerine', 'Non-Passerine Aves'}

CLADE_PREFIX_TO_GROUP = [
    ('Passeriformes', 'Passerine'),
    ('Oscines', 'Passerine'),
    ('Passerellidae', 'Passerine'),
    ('Fringillidae', 'Passerine'),
    ('Estrildidae', 'Passerine'),
    ('Sylviidae', 'Passerine'),
    ('Corvidae', 'Passerine'),
    ('Birds', 'Non-Passerine Aves'),
    ('Palaeognathae', 'Non-Passerine Aves'),
    ('CoreLandbirds', 'Non-Passerine Aves'),
    ('CoreWaterbirds', 'Non-Passerine Aves'),
    ('Psittaciformes', 'Non-Passerine Aves'),
    ('Falconidae', 'Non-Passerine Aves'),
    ('Anatidae', 'Non-Passerine Aves'),
    ('Columbidae', 'Non-Passerine Aves'),
    ('AccipiTriidae', 'Non-Passerine Aves'),
    ('Mammals', 'Mammal'),
    ('Hominidae', 'Mammal'),
    ('Rodentia', 'Mammal'),
    ('Muridae', 'Mammal'),
    ('Cetacea', 'Mammal'),
    ('Marsupials', 'Mammal'),
    ('Laurasiatheria', 'Mammal'),
    ('Yangochiroptera', 'Mammal'),
    ('Squamata', 'Reptile'),
    ('Lacertidae', 'Reptile'),
    ('Cryptodira', 'Reptile'),
    ('Cheloniidae', 'Reptile'),
    ('RayFinnedFishes', 'Outgroup'),
    ('CartilaginousFishes', 'Outgroup'),
    ('Anura', 'Outgroup'),
    ('Cypriniformes', 'Outgroup'),
    ('Enterogona', 'Outgroup'),
    ('Vertebrates', 'Outgroup'),
]

TAXONOMIC_GROUPS = {}
TREE_OBJECT = None

def _strip_anc(label):
    return re.sub(r'Anc\d+$', '', label or '')

def build_taxonomic_groups_from_tree(nwk_file):
    if not os.path.exists(nwk_file):
        print(f"[WARN] {nwk_file} not found")
        return {}, None
    try:
        tree = Phylo.read(nwk_file, "newick")
    except Exception as e:
        print(f"[WARN] Newick tree could not be parsed: {e}")
        return {}, None

    all_clades = list(tree.find_clades())
    leaves = [c for c in all_clades if c.is_terminal()]
    gca_leaves = {c.name: c for c in leaves if c.name and re.match(r'GC[AF]_', c.name)}
    print(f"[v9.2] Newick tree loaded: {len(gca_leaves)} GCA/GCF leaves")

    groups = {name: 'Unclassified' for name in gca_leaves}

    for prefix, group_label in reversed(CLADE_PREFIX_TO_GROUP):
        for clade in all_clades:
            if clade.name and _strip_anc(clade.name) == prefix:
                count = 0
                for leaf in clade.get_terminals():
                    if leaf.name and leaf.name in groups:
                        groups[leaf.name] = group_label
                        count += 1
                if count > 0:
                    print(f"  Clade '{prefix}' -> '{group_label}': {count} species")

    for gca, sciname in SPECIES_NAMES.items():
        if 'Taeniopygia guttata' in sciname or 'guttata' in sciname.lower():
            groups[gca] = 'Reference'

    n_classified = sum(1 for v in groups.values() if v != 'Unclassified')
    print(f"[v9.2] Taxonomy mapping: {n_classified}/{len(groups)} classified")
    return groups, tree

def resolve_taxonomic_group(sp_key):
    if sp_key == "ZEBRAFINCH_REF":
        return "Reference"
    if sp_key in TAXONOMIC_GROUPS:
        return TAXONOMIC_GROUPS[sp_key]
    gca = SCINAME_TO_GCA.get(str(sp_key))
    if gca and gca in TAXONOMIC_GROUPS:
        return TAXONOMIC_GROUPS[gca]
    for alt in [str(sp_key).replace(' ', '_'), str(sp_key).replace('_', ' ')]:
        if alt in TAXONOMIC_GROUPS:
            return TAXONOMIC_GROUPS[alt]
        gca2 = SCINAME_TO_GCA.get(alt)
        if gca2 and gca2 in TAXONOMIC_GROUPS:
            return TAXONOMIC_GROUPS[gca2]
    return "Unclassified"

def resolve_taxonomic_group_for_entry(name, info=None):
    sp_key = resolve_species_from_entry(name, info)
    return resolve_taxonomic_group(sp_key)

def resolve_species_from_entry(name, info=None):
    if info:
        if info.get('species_id'):
            return info['species_id']
        if info.get('species_name'):
            return info['species_name']
    if name == 'ZEBRAFINCH_REF':
        return name
    gca = SCINAME_TO_GCA.get(name)
    if gca:
        return gca
    for gca_code, sciname in SPECIES_NAMES.items():
        if sciname.replace(' ', '_') in name or name.startswith(sciname.replace(' ', '_')):
            return gca_code
    return name

def classify_copy_type(name, info):
    if name == 'ZEBRAFINCH_REF' or info.get('is_grc_reference'):
        return 'GRC'
    group = resolve_taxonomic_group_for_entry(name, info)
    if group in AVIAN_GROUPS:
        return 'Somatic'
    if group in ('Mammal', 'Reptile', 'Outgroup'):
        return 'Outgroup'
    return 'Other'

def make_locus_key(sp_id, rec):
    sp_name = SPECIES_NAMES.get(sp_id, sp_id).replace(' ', '_')
    scaffold = rec.id.split('.')[-1] if '.' in rec.id else rec.id
    start = int(rec.annotations.get('start', 0) or 0)
    size = int(rec.annotations.get('size', 0) or 0)
    locus_key = f"{sp_name}_{scaffold}_pos{start}"
    return locus_key, {
        'species_id': sp_id,
        'species_name': SPECIES_NAMES.get(sp_id, sp_id),
        'scaffold': scaffold,
        'start': start,
        'end': start + size,
        'maf_id': rec.id,
    }

TAXONOMIC_GROUPS, TREE_OBJECT = build_taxonomic_groups_from_tree(NWK_TREE_FILE)

# ==============================================================================
# 2. GENE COORDINATES
# ==============================================================================

FASTA_FILENAME = 'ZEBRAFINCH_MAIN.fasta'

GENE_RECORDS = {
    'trim71': {
        'fasta': FASTA_FILENAME,
        'scaffold': 'ptg000196l', 'start': 245549, 'end': 254943,
        'strand': '+'
    },
    'robo1_copy2': {
        'fasta': FASTA_FILENAME,
        'scaffold': 'ptg000687l', 'start': 4, 'end': 29392,
        'strand': '+'
    },
    'cpeb1': {
        'fasta': FASTA_FILENAME,
        'scaffold': 'ptg000028l', 'start': 548263, 'end': 573360,
        'strand': '-'
    },
    'dazl': {
        'fasta': FASTA_FILENAME,
        'scaffold': 'NC_044213.2', 'start': 35510329, 'end': 35525667,
        'strand': '-'
    },
    'dnd1': {
        'fasta': FASTA_FILENAME,
        'scaffold': 'NC_044225.2', 'start': 5959572, 'end': 5968890,
        'strand': '+'
    },
    'numa1': {
        'fasta': FASTA_FILENAME,
        'scaffold': 'NC_044211.2', 'start': 4100095, 'end': 4118135,
        'strand': '-'
    },
    'ddx4': {
        'fasta': FASTA_FILENAME,
        'scaffold': 'NC_044241.2', 'start': 50098518, 'end': 50118178,
        'strand': '+'
    },
}

TARGET_SPECIES_IDS = {
    'GCA_048771995.1', 'GCF_015227805.1', 'GCF_035770615.1', 'GCA_047830755.1',
    'GCA_963513975.1', 'GCF_036417665.1', 'GCA_046129695.1', 'GCF_026979565.1',
    'GCF_009819885.2', 'GCA_903797595.2', 'GCF_009819655.1', 'GCF_030490865.1',
    'GCA_046129655.1', 'GCF_020740725.1', 'GCF_009829145.1', 'GCA_016904835.1',
    'GCF_020740795.1', 'GCF_004027225.2', 'GCF_023634155.1', 'GCF_003957555.1',
    'GCF_016700215.2', 'GCF_040807025.1', 'GCA_009914755.4', 'GCA_949316315.1',
    'GCF_937001465.1', 'GCF_027887165.1', 'GCF_015237465.2', 'GCF_030867095.1',
    'GCF_037176765.1', 'GCF_905171765.1', 'GCF_905171775.1', 'GCA_944039275.1',
    'GCA_035083965.1', 'GCA_015852565.1', 'GCA_019207075.1'
}

if len(sys.argv) > 1 and sys.argv[1] in GENE_RECORDS:
    SELECTED_GENE = sys.argv[1]
else:
    print("No gene specified. Defaulting to 'trim71'.")
    SELECTED_GENE = 'trim71'

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = f"analysis_{SELECTED_GENE.lower()}_{timestamp}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

GRC_FASTA = GENE_RECORDS[SELECTED_GENE]['fasta']
STRAND = GENE_RECORDS[SELECTED_GENE]['strand']
COORDS = {
    'scaffold': GENE_RECORDS[SELECTED_GENE]['scaffold'],
    'start': GENE_RECORDS[SELECTED_GENE]['start'],
    'end': GENE_RECORDS[SELECTED_GENE]['end']
}

print(f"[v9.2] SeeKR Pipeline started for: {SELECTED_GENE.upper()}")
print(f"[v9.2] Region: {COORDS['scaffold']}:{COORDS['start']}-{COORDS['end']} ({STRAND})")
print(f"[v9.2] Output: {OUTPUT_DIR}")

# ==============================================================================
# 3. SQLite CACHE ENGINE
# ==============================================================================

DB_PATH = os.path.join(OUTPUT_DIR, f"seekr_v9_cache_{SELECTED_GENE}.db")
CACHE_BATCH_SIZE = 10000

def init_sqlite_cache(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA cache_size = 2000000")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA locking_mode = EXCLUSIVE")
        
        conn.execute("""
            CREATE TABLE IF NOT EXISTS locus_cache (
                locus_key TEXT PRIMARY KEY,
                species_id TEXT,
                species_name TEXT,
                scaffold TEXT,
                start INTEGER,
                end INTEGER,
                is_grc_reference INTEGER DEFAULT 0,
                full_dna TEXT,
                protein TEXT,
                length INTEGER,
                gc3_bias REAL,
                total_gc_content REAL,
                total_stop_codons INTEGER,
                hydrophobicity REAL,
                isoelectric_point REAL,
                sequence_entropy REAL,
                cpg_oe REAL,
                enc REAL,
                computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                version TEXT DEFAULT 'v9.2'
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_species ON locus_cache(species_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scaffold ON locus_cache(scaffold)")
        print(f"[v9.2] SQLite Cache initialized: {db_path}")

def cache_locus_batch(db_path, locus_batch):
    if not locus_batch:
        return
    
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA journal_mode = OFF")
        
        data = []
        for locus_key, data_dict in locus_batch.items():
            data.append((
                locus_key,
                data_dict.get('species_id', ''),
                data_dict.get('species_name', ''),
                data_dict.get('scaffold', ''),
                data_dict.get('start', 0),
                data_dict.get('end', 0),
                1 if data_dict.get('is_grc_reference') else 0,
                data_dict.get('full_dna', ''),
                data_dict.get('protein', ''),
                data_dict.get('length', 0),
                data_dict.get('gc3_bias', 0.0),
                data_dict.get('total_gc_content', 0.0),
                data_dict.get('total_stop_codons', 0),
                data_dict.get('hydrophobicity', 0.0),
                data_dict.get('isoelectric_point', 0.0),
                data_dict.get('sequence_entropy', 0.0),
                data_dict.get('cpg_oe', float('nan')),
                data_dict.get('enc', float('nan'))
            ))
        
        conn.executemany("""
            INSERT OR REPLACE INTO locus_cache (
                locus_key, species_id, species_name, scaffold, start, end,
                is_grc_reference, full_dna, protein, length,
                gc3_bias, total_gc_content, total_stop_codons,
                hydrophobicity, isoelectric_point, sequence_entropy,
                cpg_oe, enc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, data)
        conn.commit()

def get_cached_loci_set(db_path):
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute("SELECT locus_key FROM locus_cache")
        return {row[0] for row in cursor.fetchall()}

def get_cached_loci_count(db_path):
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute("SELECT COUNT(*) FROM locus_cache")
        return cursor.fetchone()[0]

init_sqlite_cache(DB_PATH)

# ==============================================================================
# 4. BIOCHEMICAL HELPER FUNCTIONS (RAM-PROTECTED)
# ==============================================================================

def get_grc_sequence(fasta_file, scaffold, start, end):
    sequence = []
    try:
        with open(fasta_file, "r") as f:
            found = False
            for line in f:
                if line.startswith(">"):
                    found = scaffold in line
                    continue
                if found:
                    sequence.append(line.strip())
        full_seq = "".join(sequence)
        return full_seq[start - 1:end].upper()
    except Exception as e:
        print(f"GRC extraction error: {e}")
        return ""

def find_longest_orf_protein(dna_sequence, strand):
    """RAM-PROTECTED ORF finder"""
    if not dna_sequence or len(dna_sequence) < 3:
        return "", 0
    
    remainder = len(dna_sequence) % 3
    if remainder != 0:
        dna_sequence = dna_sequence[:-remainder]

    if strand == '-':
        dna_sequence = str(Seq(dna_sequence).reverse_complement())
        
    longest_protein = ""
    max_protein_length = 10000
    
    for frame in range(3):
        frame_dna = dna_sequence[frame:]
        frame_remainder = len(frame_dna) % 3
        if frame_remainder != 0:
            frame_dna = frame_dna[:-frame_remainder]
            
        if not frame_dna or len(frame_dna) < 3:
            continue
            
        full_translation = str(Seq(frame_dna).translate(table=1))
        if len(full_translation) > max_protein_length * 2:
            continue
            
        for match in re.finditer(r'M[^*]*', full_translation):
            protein_candidate = match.group(0)
            if len(protein_candidate) > max_protein_length:
                protein_candidate = protein_candidate[:max_protein_length]
            if len(protein_candidate) > len(longest_protein):
                longest_protein = protein_candidate
                
    return longest_protein, len(longest_protein)

def calculate_codon_bias_safe(dna):
    if not dna or len(dna) < 3:
        return 0.0
    dna = dna[:len(dna) - len(dna) % 3]
    if len(dna) < 3:
        return 0.0
    gc3 = sum(1 for i in range(2, len(dna), 3) if dna[i] in "GCgc")
    return round(gc3 / (len(dna) // 3), 4) if len(dna) // 3 > 0 else 0.0

def calculate_enc_safe(dna):
    """RAM-PROTECTED ENC - ONLY exact 3-base codons!"""
    if not dna or len(dna) < 60:
        return float('nan')
    
    dna = dna.upper()
    dna = dna[:len(dna) - len(dna) % 3]
    if len(dna) < 60:
        return float('nan')

    codon_aa = {}
    for i in range(0, len(dna), 3):
        codon = dna[i:i+3]
        if len(codon) != 3 or any(b not in 'ACGT' for b in codon):
            continue
        try:
            aa = str(Seq(codon).translate())
            if aa != '*':
                codon_aa.setdefault(aa, Counter())[codon] += 1
        except Exception:
            continue

    aa_degeneracy = {
        'F': 2, 'L': 6, 'I': 3, 'M': 1, 'V': 4, 'S': 6, 'P': 4,
        'T': 4, 'A': 4, 'Y': 2, '*': 0, 'H': 2, 'Q': 2, 'N': 2,
        'K': 2, 'D': 2, 'E': 2, 'C': 2, 'W': 1, 'R': 6, 'G': 4
    }
    fk_by_size = {2: [], 3: [], 4: [], 6: []}

    for aa, counts in codon_aa.items():
        deg = aa_degeneracy.get(aa, 0)
        if deg < 2:
            continue
        n = sum(counts.values())
        if n < 2:
            continue
        sum_sq = sum(c**2 for c in counts.values())
        f = (sum_sq - n) / (n * (n - 1))
        fk_by_size.get(deg, []).append(f)

    def mean_f(fk_list):
        return sum(fk_list) / len(fk_list) if fk_list else None

    f2 = mean_f(fk_by_size[2])
    f3 = mean_f(fk_by_size[3])
    f4 = mean_f(fk_by_size[4])
    f6 = mean_f(fk_by_size[6])

    available_f = [f for f in [f2, f3, f4, f6] if f is not None and f > 0]
    if not available_f:
        return float('nan')
    fallback = sum(available_f) / len(available_f)

    def safe_f(f):
        return f if (f is not None and f > 0) else fallback

    try:
        enc = 2 + 9/safe_f(f2) + 1/safe_f(f3) + 5/safe_f(f4) + 3/safe_f(f6)
        return round(min(max(enc, 20.0), 61.0), 3)
    except ZeroDivisionError:
        return float('nan')

def calculate_total_stop_codons_safe(dna):
    if not dna:
        return 0
    total = 0
    for f in range(3):
        frame_dna = dna[f:]
        frame_dna = frame_dna[:len(frame_dna) - len(frame_dna) % 3]
        if frame_dna:
            try:
                total += str(Seq(frame_dna).translate(table=1)).count('*')
            except Exception:
                continue
    return total

def calculate_total_gc_content_safe(dna_sequence):
    if not dna_sequence:
        return 0.0
    gc_count = sum(dna_sequence.count(c) for c in "GCgc")
    return round(gc_count / len(dna_sequence), 4)

def calculate_sequence_entropy_safe(sequence):
    if not sequence:
        return 0.0
    counts = Counter(sequence)
    total_chars = len(sequence)
    return round(-sum((c / total_chars) * math.log2(c / total_chars) for c in counts.values()), 4)

def calculate_cpg_oe_safe(dna_sequence):
    if not dna_sequence or len(dna_sequence) < 10:
        return float('nan')
    seq = dna_sequence.upper()
    n = len(seq)
    n_c = seq.count('C')
    n_g = seq.count('G')
    n_cpg = seq.count('CG')
    if n_c == 0 or n_g == 0:
        return float('nan')
    p_c = n_c / n
    p_g = n_g / n
    expected = p_c * p_g * n
    if expected == 0:
        return float('nan')
    return round((n_cpg / expected), 4)

def calculate_hydrophobicity_safe(protein):
    if not protein or len(protein) < 5:
        return 0.0
    try:
        return round(ProteinAnalysis(str(protein)).gravy(), 4)
    except Exception:
        return 0.0

def calculate_isoelectric_point_safe(protein):
    try:
        clean_protein = str(protein).replace("-", "").replace("X", "").replace("*", "")
        if not clean_protein or len(clean_protein) < 2:
            return 0.0
        return round(ProteinAnalysis(clean_protein).isoelectric_point(), 2)
    except Exception:
        return 0.0

# ==============================================================================
# 5. MAF PIPELINE (RAM-OPTIMIZED)
# ==============================================================================

def run_seekr_pipeline_v9(maf_path, target_gene_name, grc_fasta,
                           grc_coords, grc_strand, db_path, force_recompute=False):
    
    print(f"\n[v9.2] SeeKR Pipeline started for {target_gene_name}")
    
    grc_dna = get_grc_sequence(grc_fasta, grc_coords['scaffold'], 
                               grc_coords['start'], grc_coords['end'])
    if not grc_dna:
        print(f"[ERROR] Region not found in FASTA!")
        return {}, {}
    
    print(f"[v9.2] Reference sequence: {len(grc_dna)} bp")
    
    K = 15
    grc_kmers = {grc_dna[i:i+K] for i in range(len(grc_dna)-K+1)} if len(grc_dna) >= K else set()
    print(f"[v9.2] K-mer catalog: {len(grc_kmers)} K-mers")
    
    cached_loci = set()
    if not force_recompute:
        cached_loci = get_cached_loci_set(db_path)
        if cached_loci:
            print(f"[v9.2] Checkpoint: {len(cached_loci)} loci already in DB")
    
    # Add reference
    if "ZEBRAFINCH_REF" not in cached_loci:
        ref_prot, ref_plen = find_longest_orf_protein(grc_dna, grc_strand)
        ref_data = {
            "species_id": "ZEBRAFINCH_REF",
            "species_name": "Taeniopygia guttata (GRC)",
            "scaffold": grc_coords['scaffold'],
            "start": grc_coords['start'],
            "end": grc_coords['end'],
            "is_grc_reference": True,
            "full_dna": grc_dna,
            "protein": ref_prot,
            "length": ref_plen,
            "gc3_bias": calculate_codon_bias_safe(grc_dna),
            "total_gc_content": calculate_total_gc_content_safe(grc_dna),
            "total_stop_codons": calculate_total_stop_codons_safe(grc_dna),
            "hydrophobicity": calculate_hydrophobicity_safe(ref_prot),
            "isoelectric_point": calculate_isoelectric_point_safe(ref_prot),
            "sequence_entropy": calculate_sequence_entropy_safe(ref_prot),
            "cpg_oe": calculate_cpg_oe_safe(grc_dna),
            "enc": calculate_enc_safe(grc_dna)
        }
        cache_locus_batch(db_path, {"ZEBRAFINCH_REF": ref_data})
        cached_loci.add("ZEBRAFINCH_REF")
    
    results = {"ZEBRAFINCH_REF": ref_data}
    hit_positions = {}
    batch_cache = {}
    
    open_func = gzip.open if maf_path.endswith('.gz') else open
    mode = 'rt' if maf_path.endswith('.gz') else 'r'
    
    total_blocks = 0
    hit_blocks = 0
    new_loci_count = 0
    cached_hits = 0
    start_time = time.time()
    
    with open_func(maf_path, mode) as handle:
        print(f"[v9.2] Scanning MAF file...")
        
        for alignment in AlignIO.parse(handle, "maf"):
            total_blocks += 1
            
            if total_blocks % 100000 == 0:
                elapsed = time.time() - start_time
                speed = total_blocks / elapsed if elapsed > 0 else 0
                print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] "
                      f"Blocks: {total_blocks:,} | Speed: {speed:.0f} blocks/s")
            
            # K-mer test
            block_is_target = False
            best_containment = 0.0
            
            for rec in alignment:
                block_dna = str(rec.seq).replace("-", "").upper()
                if len(block_dna) < K:
                    continue
                block_kmers = {block_dna[j:j+K] for j in range(len(block_dna)-K+1)}
                containment = len(block_kmers.intersection(grc_kmers)) / len(block_kmers) if block_kmers else 0.0
                if containment > best_containment:
                    best_containment = containment
                if containment > 0.15:
                    block_is_target = True
                    break
            
            if not block_is_target:
                continue
                
            hit_blocks += 1
            
            for rec in alignment:
                m = re.search(r'(GC[AF]_\d+\.\d+)', rec.id)
                sp_id = m.group(1) if m else rec.id.split('.')[0]
                
                if sp_id not in TARGET_SPECIES_IDS:
                    continue
                    
                locus_key, meta = make_locus_key(sp_id, rec)
                
                if locus_key in cached_loci:
                    cached_hits += 1
                    continue
                    
                aligned_seq = str(rec.seq).upper()
                clean_seq = re.sub(r'[^ACGT]', '', aligned_seq)
                full_dna = clean_seq
                
                if len(full_dna) > 10:
                    prot, plen = find_longest_orf_protein(full_dna, grc_strand)
                    
                    locus_data = {
                        **meta,
                        'is_grc_reference': False,
                        'full_dna': full_dna,
                        'protein': prot,
                        'length': plen,
                        'gc3_bias': calculate_codon_bias_safe(full_dna),
                        'total_gc_content': calculate_total_gc_content_safe(full_dna),
                        'total_stop_codons': calculate_total_stop_codons_safe(full_dna),
                        'hydrophobicity': calculate_hydrophobicity_safe(prot),
                        'isoelectric_point': calculate_isoelectric_point_safe(prot),
                        'sequence_entropy': calculate_sequence_entropy_safe(prot),
                        'cpg_oe': calculate_cpg_oe_safe(full_dna),
                        'enc': calculate_enc_safe(full_dna)
                    }
                    
                    batch_cache[locus_key] = locus_data
                    results[locus_key] = locus_data
                    new_loci_count += 1
                    
                    g_start = meta['start']
                    g_size = int(rec.annotations.get('size', 0) or 0)
                    hit_positions.setdefault(locus_key, []).append({
                        'species_id': sp_id,
                        'species_name': meta['species_name'],
                        'scaffold': meta['scaffold'],
                        'start': g_start,
                        'end': g_start + g_size,
                        'containment': round(best_containment, 3)
                    })
                    
                    if len(batch_cache) >= CACHE_BATCH_SIZE:
                        cache_locus_batch(db_path, batch_cache)
                        cached_loci.update(batch_cache.keys())
                        print(f"  [BATCH] {len(batch_cache)} loci written")
                        batch_cache.clear()
    
    if batch_cache:
        cache_locus_batch(db_path, batch_cache)
    
    elapsed = time.time() - start_time
    speed = total_blocks / elapsed if elapsed > 0 else 0
    
    print(f"\n[v9.2] Scan complete:")
    print(f"  - Blocks: {total_blocks:,}")
    print(f"  - Hits: {hit_blocks:,}")
    print(f"  - New loci: {new_loci_count}")
    print(f"  - From cache: {cached_hits}")
    print(f"  - Speed: {speed:.0f} blocks/s")
    print(f"  - Total loci: {len(results)}")
    
    return results, hit_positions

# ==============================================================================
# 6. SEEKR ANALYZER CLASS - KOMPLETT
# ==============================================================================

class SeeKR_Analyzer:
    def __init__(self, gene_data_dict, gene_name, out_dir):
        self.data = gene_data_dict
        self.gene_name = gene_name
        self.out_dir = out_dir

    # --- Statistics ---
    def run_statistics(self):
        stats_file = os.path.join(self.out_dir, f"seekr_stats_v9_{self.gene_name}.txt")
        with open(stats_file, "w") as f:
            f.write(f"--- SeeKR v9.2 STATS REPORT FOR {self.gene_name.upper()} ---\n\n")
            header = (f"{'Locus':<42} {'Species':<28} {'Scaffold':<18} {'Start':>10} "
                      f"{'CopyType':<8} {'Group':<20} {'GC3':>8} {'TotalGC':>8} {'Length':>8} "
                      f"{'StopCod':>8} {'Hydro':>8} {'pI':>6} {'Entropy':>8} "
                      f"{'CpG_OE':>8} {'ENC':>7}\n")
            f.write(header)
            f.write("-" * len(header) + "\n")
            for name, info in self.data.items():
                enc_val = info.get('enc', float('nan'))
                enc_str = f"{enc_val:>7.2f}" if not (isinstance(enc_val, float) and math.isnan(enc_val)) else f"{'nan':>7}"
                copy_type = classify_copy_type(name, info)
                sp_label = info.get('species_name', name)
                f.write(
                    f"{name:<42} "
                    f"{str(sp_label)[:28]:<28} "
                    f"{str(info.get('scaffold', '-'))[:18]:<18} "
                    f"{info.get('start', 0):>10} "
                    f"{copy_type:<8} "
                    f"{resolve_taxonomic_group_for_entry(name, info):<20} "
                    f"{info.get('gc3_bias', 0.0):>8.4f} "
                    f"{info.get('total_gc_content', 0.0):>8.4f} "
                    f"{info.get('length', 0):>8} "
                    f"{info.get('total_stop_codons', 0):>8} "
                    f"{info.get('hydrophobicity', 0.0):>8.4f} "
                    f"{info.get('isoelectric_point', 0.0):>6.2f} "
                    f"{info.get('sequence_entropy', 0.0):>8.4f} "
                    f"{info.get('cpg_oe', float('nan')):>8.4f} "
                    f"{enc_str}\n"
                )
        print(f"[v9.2] Stats saved: {stats_file}")

        stats_data = []
        for name, info in self.data.items():
            stats_data.append({
                'Locus': name,
                'Species': info.get('species_name', name),
                'Scaffold': info.get('scaffold', ''),
                'Start': info.get('start', 0),
                'End': info.get('end', 0),
                'Copy_Type': classify_copy_type(name, info),
                'Group': resolve_taxonomic_group_for_entry(name, info),
                'Length': info.get('length', 0),
                'GC3_Bias': info.get('gc3_bias', 0.0),
                'Total_GC': info.get('total_gc_content', 0.0),
                'Stop_Codons': info.get('total_stop_codons', 0),
                'Hydrophobicity': info.get('hydrophobicity', 0.0),
                'pI': info.get('isoelectric_point', 0.0),
                'Entropy': info.get('sequence_entropy', 0.0),
                'CpG_OE': info.get('cpg_oe', float('nan')),
                'ENC': info.get('enc', float('nan'))
            })
        csv_path = os.path.join(self.out_dir, f"stats_v9_{self.gene_name}.csv")
        pd.DataFrame(stats_data).to_csv(csv_path, index=False)
        print(f"[v9.2] CSV saved: {csv_path} ({len(stats_data)} loci)")

    # --- Alpha-Fog ---
    def plot_alpha_fog_boomerang(self, save_html=True):
        df_list = []
        for name, info in self.data.items():
            copy_type = classify_copy_type(name, info)
            group = resolve_taxonomic_group_for_entry(name, info)
            df_list.append({
                'Locus': name,
                'Species': info.get('species_name', name),
                'Copy_Type': copy_type,
                'Group': group,
                'GC3': info.get('gc3_bias', 0.0),
                'ENC': info.get('enc', float('nan')),
                'Hydrophobicity': info.get('hydrophobicity', 0.0),
                'CpG_OE': info.get('cpg_oe', float('nan')),
            })
        df = pd.DataFrame(df_list)
        df_somatic = df[df['Copy_Type'] == 'Somatic'].dropna()
        df_grc = df[df['Copy_Type'] == 'GRC'].dropna()
        df_outgroup = df[df['Copy_Type'] == 'Outgroup'].dropna()

        if len(df_somatic) < 3:
            print("[v9.2] Alpha-Fog: Too few somatic copies.")
            return

        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(
            df_somatic['GC3'], df_somatic['ENC'], df_somatic['Hydrophobicity'],
            c='lightgray', alpha=0.2, s=30, label='Somatic Fog',
            edgecolors='none', depthshade=False
        )

        if not df_outgroup.empty:
            ax.scatter(
                df_outgroup['GC3'], df_outgroup['ENC'], df_outgroup['Hydrophobicity'],
                c='purple', alpha=0.7, s=80, label='Outgroup',
                edgecolors='black', linewidths=0.5
            )

        ax.scatter(
            df_grc['GC3'], df_grc['ENC'], df_grc['Hydrophobicity'],
            c='crimson', alpha=0.9, s=150, label='GRC Superparalogs',
            edgecolors='darkred', linewidths=1.2, marker='*'
        )

        for _, row in df_grc.iterrows():
            ax.text(
                row['GC3'], row['ENC'], row['Hydrophobicity'],
                f"  {row['Species'][:15]}",
                fontsize=7, color='darkred', alpha=0.8
            )

        ax.set_xlabel('GC3 Bias', fontsize=12)
        ax.set_ylabel('ENC', fontsize=12)
        ax.set_zlabel('Hydrophobicity', fontsize=12)
        ax.set_title(f'Alpha-Fog Boomerang: {self.gene_name.upper()}', fontsize=14)
        ax.legend(loc='upper left', fontsize=10)

        out_img = os.path.join(self.out_dir, f'alpha_fog_boomerang_{self.gene_name}.png')
        plt.tight_layout()
        plt.savefig(out_img, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[v9.2] Alpha-Fog saved: {out_img}")

    # --- dN/dS with Augustin ---
    def calculate_dnds_v9(self, avian_only=True, use_augustin=True):
        ref_info = self.data.get("ZEBRAFINCH_REF")
        if not ref_info or not ref_info.get("full_dna"):
            print("[v9.2] dN/dS: No reference DNA")
            return None

        ref_dna = ref_info["full_dna"]
        ref_dna = ref_dna[:len(ref_dna) - len(ref_dna) % 3]

        rows = []
        background_kappa = 2.5

        for sp_name, info in self.data.items():
            if sp_name == "ZEBRAFINCH_REF":
                continue

            group = resolve_taxonomic_group_for_entry(sp_name, info)
            if avian_only and group not in AVIAN_GROUPS:
                continue

            sp_dna = info.get("full_dna", "")
            if not sp_dna or len(sp_dna) < 30:
                continue
            sp_dna = sp_dna[:len(sp_dna) - len(sp_dna) % 3]

            min_len = min(len(ref_dna), len(sp_dna))
            min_len -= min_len % 3
            r = ref_dna[:min_len].upper()
            s = sp_dna[:min_len].upper()

            S_total, N_total = 0.0, 0.0
            Sd, Nd = 0.0, 0.0

            for i in range(0, min_len, 3):
                c_ref = r[i:i+3]
                c_sp = s[i:i+3]
                if len(c_ref) < 3 or len(c_sp) < 3:
                    continue
                if any(b not in 'ACGT' for b in c_ref + c_sp):
                    continue

                syn_r, non_r = self._count_synonymous_sites(c_ref)
                syn_s, non_s = self._count_synonymous_sites(c_sp)
                S_total += (syn_r + syn_s) / 2
                N_total += (non_r + non_s) / 2

                aa_ref = str(Seq(c_ref).translate())
                aa_sp = str(Seq(c_sp).translate())
                if c_ref != c_sp:
                    if aa_ref == aa_sp:
                        Sd += 1
                    else:
                        Nd += 1

            if S_total <= 0 or N_total <= 0:
                continue

            pS = Sd / S_total
            pN = Nd / N_total
            is_saturated = (pN >= 0.65)

            dS = self._jukes_cantor(pS)
            dN = self._jukes_cantor(pN)

            if use_augustin and (pN >= 0.75 or dS > 2.0):
                omega = self._augustin_correction(dN, dS, pN, pS, background_kappa)
                correction_used = 'AUGUSTIN'
            else:
                omega = dN / dS if (dS > 0 and not math.isnan(dS)) else float('nan')
                correction_used = 'STANDARD'

            rows.append({
                'Locus': sp_name,
                'Species': info.get('species_name', sp_name),
                'Copy_Type': classify_copy_type(sp_name, info),
                'Group': group,
                'pS': round(pS, 5),
                'pN': round(pN, 5),
                'dS': round(dS, 5),
                'dN': round(dN, 5),
                'dN_dS': round(omega, 4) if not math.isnan(omega) else float('nan'),
                'Saturated': 'YES' if is_saturated else 'no',
                'Correction': correction_used
            })

        if not rows:
            print("[v9.2] dN/dS: No valid pairs.")
            return None

        df = pd.DataFrame(rows).sort_values('dN_dS', ascending=False, na_position='last')
        csv_out = os.path.join(self.out_dir, f"dnds_v9_{self.gene_name}.csv")
        df.to_csv(csv_out, index=False)
        print(f"[v9.2] dN/dS saved: {csv_out}")
        return df

    @staticmethod
    def _count_synonymous_sites(codon):
        if len(codon) != 3 or '*' in codon:
            return 0.0, 0.0
        bases = "ACGT"
        syn, nonsyn = 0.0, 0.0
        for pos in range(3):
            orig = codon[pos]
            aa_orig = str(Seq(codon).translate())
            changes = 0
            syn_changes = 0
            for b in bases:
                if b == orig:
                    continue
                mut = list(codon)
                mut[pos] = b
                try:
                    aa_mut = str(Seq("".join(mut)).translate())
                except Exception:
                    continue
                if aa_mut == '*':
                    nonsyn += 1/3
                    changes += 1
                    continue
                changes += 1
                if aa_mut == aa_orig:
                    syn_changes += 1
            if changes > 0:
                syn += syn_changes / (3 * changes)
                nonsyn += (changes - syn_changes) / (3 * changes)
        return syn, nonsyn

    @staticmethod
    def _jukes_cantor(p):
        if p is None or (isinstance(p, float) and math.isnan(p)):
            return float('nan')
        if p <= 0.0:
            return 0.0
        if p >= 0.75:
            return 5.0
        if p >= 0.65:
            try:
                return -0.75 * math.log(max(1e-10, 1.0 - (4.0/3.0) * p))
            except ValueError:
                return 5.0
        return -0.75 * math.log(1.0 - (4.0/3.0) * p)

    @staticmethod
    def _tamura_nei_correction(pN, pS, kappa=2.5):
        if pN is None or (isinstance(pN, float) and math.isnan(pN)):
            return float('nan')
        if pN <= 0.0:
            return 0.0
        if pN >= 0.85:
            return 4.0
        try:
            return -0.75 * math.log(max(1e-10, 1.0 - (4.0/3.0) * pN)) * (kappa / (kappa + 1))
        except ValueError:
            return 4.0

    @staticmethod
    def _augustin_correction(dN, dS, pN, pS, background_kappa=2.5):
        if dS <= 2.0:
            return dN / dS if dS > 0 else float('nan')
        if dS > 2.0:
            kappa_factor = background_kappa / (background_kappa + 1)
            dN_corr = SeeKR_Analyzer._tamura_nei_correction(pN, pS, background_kappa)
            dN_renorm = dN_corr * kappa_factor
            return min(dN_renorm / dS, 10.0)
        return float('nan')

    # --- Clustermap ---
    def plot_locus_clustermap(self):
        names = list(self.data.keys())
        if len(names) < 4:
            print("[v9.2] Clustermap: Too few loci.")
            return

        feature_cols = ["gc3_bias", "total_gc_content", "hydrophobicity",
                        "isoelectric_point", "sequence_entropy", "enc"]
        feat_matrix, valid_names = [], []
        for n in names:
            feats = [self.data[n].get(c, np.nan) for c in feature_cols]
            if any(f is None or (isinstance(f, float) and math.isnan(f)) for f in feats):
                continue
            feat_matrix.append(feats)
            valid_names.append(n)

        if len(valid_names) < 4:
            print("[v9.2] Clustermap: Too few complete data.")
            return

        X_scaled = StandardScaler().fit_transform(np.array(feat_matrix))
        from scipy.spatial.distance import pdist, squareform
        dist_matrix = squareform(pdist(X_scaled, metric='euclidean'))

        labels = [n[:40] for n in valid_names]
        copy_types = [classify_copy_type(n, self.data[n]) for n in valid_names]
        row_colors = [COPY_TYPE_COLORS.get(ct, '#999999') for ct in copy_types]
        dist_df = pd.DataFrame(dist_matrix, index=labels, columns=labels)

        try:
            cluster_grid = sns.clustermap(
                dist_df, cmap="YlGnBu",
                row_colors=row_colors, col_colors=row_colors,
                figsize=(max(14, len(valid_names) * 0.55), max(12, len(valid_names) * 0.5)),
                xticklabels=True, yticklabels=True, dendrogram_ratio=0.15
            )
            cluster_grid.figure.suptitle(f"v9.2 Locus Clustermap: {self.gene_name}", y=1.02)
            out_img = os.path.join(self.out_dir, f"locus_clustermap_v9_{self.gene_name}.png")
            cluster_grid.savefig(out_img, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"[v9.2] Clustermap saved: {out_img}")
        except Exception as e:
            print(f"[v9.2] Clustermap failed: {e}")

    # --- Exon/Intron ---
    def plot_exon_intron_architecture(self):
        maf_file = os.path.join(self.out_dir, f"{self.gene_name}_aligned_filtered.maf")
        if not os.path.exists(maf_file):
            print("[v9.2] Exon/Intron: No MAF file found.")
            return

        try:
            blocks = []
            for block in AlignIO.parse(maf_file, "maf"):
                block_dict = {}
                for rec in block:
                    sp_id = rec.id.split('.')[0]
                    sp_name = SPECIES_NAMES.get(sp_id, sp_id)
                    block_dict[sp_name] = str(rec.seq).upper()
                blocks.append(block_dict)

            sp_seqs = {}
            for block_dict in blocks:
                for sp_name, seq in block_dict.items():
                    sp_seqs.setdefault(sp_name, []).append(seq)
            sp_seqs = {k: "".join(v) for k, v in sp_seqs.items()}

            ordered = []
            if "ZEBRAFINCH_REF" in sp_seqs:
                ordered.append("ZEBRAFINCH_REF")
            ordered += [k for k in sp_seqs if k not in ordered]

            fig_h = max(4, len(ordered) * 0.55 + 1.5)
            fig, ax = plt.subplots(figsize=(16, fig_h))
            max_len = 0

            for idx, sp_name in enumerate(ordered):
                seq = sp_seqs[sp_name]
                seq_len = len(seq)
                if seq_len > max_len:
                    max_len = seq_len

                is_ref = (sp_name == "ZEBRAFINCH_REF")
                ec = "#d73027" if is_ref else "#2166ac"
                lw = 1.5 if is_ref else 0.5

                ax.plot([0, seq_len], [idx, idx], color='lightgray', lw=0.8, zorder=1)

                in_exon = False
                ex_start = 0
                for pos, nuc in enumerate(seq):
                    if nuc != '-' and not in_exon:
                        ex_start = pos
                        in_exon = True
                    elif nuc == '-' and in_exon:
                        width = pos - ex_start
                        if width > 0:
                            ax.add_patch(patches.FancyBboxPatch(
                                (ex_start, idx - 0.28), width, 0.56,
                                boxstyle="round,pad=1",
                                linewidth=lw, edgecolor=ec,
                                facecolor=ec, alpha=0.85, zorder=2
                            ))
                        in_exon = False
                if in_exon:
                    width = len(seq) - ex_start
                    ax.add_patch(patches.FancyBboxPatch(
                        (ex_start, idx - 0.28), width, 0.56,
                        boxstyle="round,pad=1",
                        linewidth=lw, edgecolor=ec,
                        facecolor=ec, alpha=0.85, zorder=2
                    ))

            ax.set_xlim(-50, max_len + 50)
            ax.set_ylim(-0.8, len(ordered) - 0.2)
            ax.set_yticks(range(len(ordered)))
            ax.set_yticklabels([s[:30] for s in ordered], fontsize=7)
            ax.set_xlabel("Alignment Position (bp)")
            ax.set_title(f"Exon/Intron Architecture: {self.gene_name}")

            out_img = os.path.join(self.out_dir, f"exon_intron_v9_{self.gene_name}.png")
            plt.tight_layout()
            plt.savefig(out_img, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"[v9.2] Exon/Intron saved: {out_img}")
        except Exception as e:
            print(f"[v9.2] Exon/Intron failed: {e}")

    def plot_average_architecture(self, n_bins=200):
        print("[v9.2] Average Architecture: Skipped (requires filtered MAF)")

    # --- MAF Hit Visualization ---
    def plot_maf_hit_positions(self, hit_positions):
        if not hit_positions:
            print("[v9.2] MAF Hits: No position data.")
            return

        relevant = {}
        for locus_key, hits in hit_positions.items():
            species_id = hits[0].get('species_id', '') if hits else ''
            if species_id in TARGET_SPECIES_IDS:
                relevant[locus_key] = hits
        if not relevant:
            relevant = hit_positions

        fig, ax = plt.subplots(figsize=(18, max(5, len(relevant) * 0.45 + 2)))
        cmap = plt.cm.plasma

        all_starts = [h['start'] for hits in relevant.values() for h in hits]
        all_ends = [h['end'] for hits in relevant.values() for h in hits]
        global_min = min(all_starts) if all_starts else 0
        global_max = max(all_ends) if all_ends else 1

        for idx, (locus_key, hits) in enumerate(relevant.items()):
            ax.plot([global_min, global_max], [idx, idx], color='lightgray', lw=0.6, zorder=1)
            for h in hits:
                width = max(h['end'] - h['start'], 500)
                color_val = (h['start'] - global_min) / max(global_max - global_min, 1)
                col = cmap(color_val)
                alpha = min(0.9, 0.4 + h.get('containment', 0))
                ax.add_patch(patches.Rectangle(
                    (h['start'], idx - 0.35), width, 0.7,
                    facecolor=col, edgecolor='none', alpha=alpha, zorder=2
                ))

        ax.set_xlim(global_min - (global_max - global_min) * 0.02,
                    global_max + (global_max - global_min) * 0.02)
        ax.set_ylim(-0.8, len(relevant) - 0.2)
        ax.set_yticks(range(len(relevant)))
        ax.set_yticklabels([k[:28] for k in relevant.keys()], fontsize=6)
        ax.set_xlabel("Genomic Position (bp)")
        ax.set_title(f"SeeKR v9.2 MAF Hits: {self.gene_name}")

        out_img = os.path.join(self.out_dir, f"maf_hits_v9_{self.gene_name}.png")
        plt.tight_layout()
        plt.savefig(out_img, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[v9.2] MAF Hits saved: {out_img}")

    # --- ML Prediction ---
    def predict_gene_status(self):
        X, y, features_dict = [], [], {}

        for name, info in self.data.items():
            feats = [
                info.get('length', 0),
                info.get('gc3_bias', 0.0),
                info.get('total_gc_content', 0.0),
                info.get('total_stop_codons', 0),
                info.get('hydrophobicity', 0.0),
                info.get('isoelectric_point', 0.0),
                info.get('sequence_entropy', 0.0),
                info.get('cpg_oe', float('nan')),
                info.get('enc', float('nan'))
            ]
            if any(f is None or (isinstance(f, float) and math.isnan(f)) for f in feats[:7]):
                continue

            features_dict[name] = feats
            if name != "ZEBRAFINCH_REF":
                X.append(feats)
                y.append(1)
                pseudo = [
                    feats[0] * np.random.uniform(0.2, 0.5),
                    feats[1] * np.random.uniform(0.9, 1.1),
                    feats[2],
                    feats[3] + 15,
                    feats[4],
                    feats[5],
                    feats[6] * 0.5,
                    feats[7] * np.random.uniform(0.5, 0.8),
                    feats[8] * np.random.uniform(0.6, 0.9)
                ]
                X.append(pseudo)
                y.append(0)

        if len(X) < 4:
            print("[v9.2] ML: Too little data.")
            return None, None, None

        clf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
        clf.fit(np.array(X), np.array(y))

        print(f"\n--- v9.2 ML PREDICTION: {self.gene_name.upper()} ---")
        results_ml = []
        for name, feats in features_dict.items():
            pred = clf.predict([feats])[0]
            prob = clf.predict_proba([feats])[0][1]
            status = "FUNCTIONAL" if pred == 1 else "PSEUDOGENE / DEFECTIVE"
            print(f"  {name:<35} | {status} (p={prob:.2f})")
            results_ml.append({'Name': name, 'Prediction': status, 'Prob_Functional': round(prob, 4)})

        ml_csv = os.path.join(self.out_dir, f"ml_predictions_v9_{self.gene_name}.csv")
        pd.DataFrame(results_ml).to_csv(ml_csv, index=False)
        print(f"[v9.2] ML Predictions saved: {ml_csv}")

        return clf, X, y

    def evaluate_and_plot_model(self, clf, X, y):
        X_arr, y_arr = np.array(X), np.array(y)
        preds = clf.predict(X_arr)
        probs = clf.predict_proba(X_arr)[:, 1]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        cm = confusion_matrix(y_arr, preds)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                    xticklabels=["Pseudo", "Functional"],
                    yticklabels=["Pseudo", "Functional"])
        axes[0].set_title(f"Confusion Matrix: {self.gene_name}")

        fpr, tpr, _ = roc_curve(y_arr, probs)
        roc_auc = auc(fpr, tpr)
        axes[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.2f}")
        axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
        axes[1].set_title(f"ROC Curve: {self.gene_name}")
        axes[1].legend()

        feature_names = ["Length", "GC3_Bias", "Total_GC", "Stop_Codons",
                         "Hydrophobicity", "pI", "Entropy", "CpG_OE", "ENC"]
        importances = clf.feature_importances_
        axes[2].barh(feature_names, importances, color="steelblue")
        axes[2].set_title(f"Feature Importances: {self.gene_name}")

        out_img = os.path.join(self.out_dir, f"model_evaluation_v9_{self.gene_name}.png")
        plt.tight_layout()
        plt.savefig(out_img, dpi=300)
        plt.close()
        print(f"[v9.2] Model Evaluation saved: {out_img}")

    # --- Interactive Plots ---
    def generate_interactive_plots(self):
        try:
            import plotly.graph_objects as go
            import plotly.express as px

            rows = []
            for name, info in self.data.items():
                rows.append({
                    'Species': name,
                    'Group': resolve_taxonomic_group(name),
                    'GC3': info.get('gc3_bias', 0.0),
                    'ENC': info.get('enc', float('nan')),
                    'Hydro': info.get('hydrophobicity', 0.0)
                })
            df = pd.DataFrame(rows).dropna()

            if len(df) >= 4:
                fig = px.scatter_3d(
                    df, x='GC3', y='ENC', z='Hydro',
                    color='Group', hover_name='Species',
                    color_discrete_map=GROUP_COLORS,
                    title=f"Interactive 3D: {self.gene_name}"
                )
                out_html = os.path.join(self.out_dir, f"interactive_pca3d_v9_{self.gene_name}.html")
                fig.write_html(out_html)
                print(f"[v9.2] Interactive plot saved: {out_html}")
        except Exception as e:
            print(f"[v9.2] Interactive plots skipped: {e}")

    def plot_rna_stability_profile(self):
        print("[v9.2] RNA Stability: Skipped (MFE disabled for RAM safety)")

    def export_proteins_for_swissmodel(self):
        output_fasta = os.path.join(self.out_dir, f"proteins_v9_{self.gene_name}.fasta")
        count = 0
        with open(output_fasta, "w") as f:
            for name, info in self.data.items():
                if info.get('protein'):
                    f.write(f">{name}_{self.gene_name}_predicted_protein\n{info['protein']}\n")
                    count += 1
        print(f"[v9.2] {count} proteins exported: {output_fasta}")

# ==============================================================================
# 7. MAIN EXECUTION
# ==============================================================================

MAF_FILE = "vgp-577way-v1-zebra_finch.single.maf.gz"

if not os.path.exists(MAF_FILE):
    print(f"ERROR: MAF file '{MAF_FILE}' not found!")
    sys.exit(1)

print("="*70)
print(f"  SeeKR v9.2 COMPLETE EDITION")
print(f"  Gene: {SELECTED_GENE.upper()}")
print(f"  SQLite Cache: {DB_PATH}")
print(f"  Output: {OUTPUT_DIR}")
print(f"  NetworkX Warning: SUPPRESSED")
print("="*70)

final_results, hit_positions = run_seekr_pipeline_v9(
    MAF_FILE, SELECTED_GENE, GRC_FASTA, COORDS, STRAND, DB_PATH,
    force_recompute=False
)

if not final_results:
    print("No results found. Pipeline stopped.")
    sys.exit(1)

analyzer = SeeKR_Analyzer(final_results, gene_name=SELECTED_GENE, out_dir=OUTPUT_DIR)

print("\n" + "="*70)
print("  v9.2 ANALYSES STARTING")
print("="*70)

print("\n[1/7] STATISTICS")
analyzer.run_statistics()

print("\n[2/7] ALPHA-FOG BOOMERANG")
analyzer.plot_alpha_fog_boomerang()

print("\n[3/7] dN/dS WITH AUGUSTIN CORRECTION")
dnds_df = analyzer.calculate_dnds_v9(avian_only=True, use_augustin=True)
if dnds_df is not None:
    print(dnds_df[['Locus', 'dN_dS', 'Correction', 'Saturated']].to_string(index=False))

print("\n[4/7] MACHINE LEARNING")
clf, X, y = analyzer.predict_gene_status()
if clf is not None:
    analyzer.evaluate_and_plot_model(clf, X, y)

print("\n[5/7] LOCUS CLUSTERMAP")
analyzer.plot_locus_clustermap()

print("\n[6/7] EXON/INTRON ARCHITECTURE")
analyzer.plot_exon_intron_architecture()

print("\n[7/7] MAF HITS & INTERACTIVE PLOTS")
analyzer.plot_maf_hit_positions(hit_positions)
analyzer.generate_interactive_plots()
analyzer.export_proteins_for_swissmodel()

print(f"\n{'='*70}")
print(f"SeeKR v9.2 COMPLETE EDITION finished!")
print(f"All results in: {OUTPUT_DIR}/")
db_size = os.path.getsize(DB_PATH) / (1024 * 1024)
print(f"DB size: {db_size:.1f} MB")
print(f"Loci in DB: {get_cached_loci_count(DB_PATH)}")
print(f"{'='*70}")

print("\n[v9.2] COMPLETE FEATURES:")
print("  ✅ NetworkX warning SUPPRESSED")
print("  ✅ SQLite Cache with checkpointing")
print("  ✅ RAM-protected ORF finding")
print("  ✅ RAM-protected ENC calculation")
print("  ✅ Augustin correction for dN/dS")
print("  ✅ Alpha-Fog Boomerang Plots")
print("  ✅ All statistics and plots saved")