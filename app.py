import streamlit as st
import torch
import torch.nn as nn
import requests
import py3Dmol
import streamlit.components.v1 as components
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import difflib
import json
import os
import datetime
import re
import base64

st.set_page_config(page_title="Peptide GenAI Studio", page_icon="🧬", layout="wide")

# ─────────────────────────────────────────────
# CUSTOM CSS — dark lab aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: #0a0e1a; color: #e2e8f0; }

.metric-card {
    background: linear-gradient(135deg, #0f1629 0%, #1a2040 100%);
    border: 1px solid #2d3a5c;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 6px 0;
}
.metric-label { font-size: 11px; color: #64748b; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 4px; }
.metric-value { font-size: 22px; font-weight: 600; color: #38bdf8; font-family: 'JetBrains Mono', monospace; }
.metric-sub   { font-size: 11px; color: #475569; margin-top: 2px; }

.score-bar-bg { background: #1e2a3a; border-radius: 6px; height: 8px; margin-top: 6px; }
.score-bar    { height: 8px; border-radius: 6px; background: linear-gradient(90deg, #06b6d4, #6366f1); }

.sequence-box {
    background: #0d1117;
    border: 1px solid #2d3a5c;
    border-left: 4px solid #06b6d4;
    border-radius: 8px;
    padding: 14px 18px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 14px;
    color: #a5f3fc;
    letter-spacing: 0.12em;
    word-break: break-all;
    line-height: 1.8;
}

.report-section {
    background: #0f1629;
    border: 1px solid #1e2d4a;
    border-radius: 10px;
    padding: 20px 24px;
    margin: 12px 0;
}
.report-section h3 { color: #38bdf8; font-size: 14px; letter-spacing: 0.06em; margin-bottom: 12px; }

.history-card {
    background: #0f1629;
    border: 1px solid #1e2d4a;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    cursor: pointer;
    transition: border-color 0.2s;
}
.history-card:hover { border-color: #06b6d4; }
.history-seq { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #94a3b8; }
.history-time { font-size: 10px; color: #475569; }

.homology-bar { display: flex; align-items: center; gap: 10px; margin: 6px 0; }
.homology-name { font-size: 12px; color: #94a3b8; width: 220px; flex-shrink: 0; }
.homology-track { flex: 1; background: #1e2a3a; border-radius: 4px; height: 6px; }
.homology-fill  { height: 6px; border-radius: 4px; }
.homology-pct   { font-size: 12px; color: #64748b; width: 40px; text-align: right; font-family: 'JetBrains Mono', monospace; }

.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.badge-amp     { background: #1a1a2e; border: 1px solid #7c3aed; color: #a78bfa; }
.badge-stable  { background: #0d2818; border: 1px solid #16a34a; color: #4ade80; }
.badge-neutral { background: #1a1f2e; border: 1px solid #0284c7; color: #38bdf8; }
.badge-delivery{ background: #1a1420; border: 1px solid #db2777; color: #f472b6; }
.badge-unstable{ background: #1a0f0f; border: 1px solid #dc2626; color: #f87171; }

.iupac-box {
    background: #0a0f1e;
    border: 1px dashed #2d3a5c;
    border-radius: 8px;
    padding: 12px 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #7dd3fc;
    line-height: 1.6;
}

.stButton>button {
    background: linear-gradient(135deg, #0284c7, #6366f1);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.stButton>button:hover { opacity: 0.88; }

.stTabs [data-baseweb="tab"] { color: #64748b; }
.stTabs [aria-selected="true"] { color: #38bdf8 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# 1. VAE ARCHITECTURE
# ─────────────────────────────────────────────
class PeptideTokenizer:
    PAD_TOKEN, SOS_TOKEN, EOS_TOKEN = '<PAD>', '<SOS>', '<EOS>'
    AMINO_ACIDS = list('ACDEFGHIKLMNPQRSTVWY')
    def __init__(self):
        all_tokens = [self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN] + self.AMINO_ACIDS
        self.token_to_idx = {t: i for i, t in enumerate(all_tokens)}
        self.idx_to_token = {i: t for t, i in self.token_to_idx.items()}
        self.pad_idx = self.token_to_idx[self.PAD_TOKEN]
        self.sos_idx = self.token_to_idx[self.SOS_TOKEN]
        self.eos_idx = self.token_to_idx[self.EOS_TOKEN]
        self.vocab_size = len(self.token_to_idx)
    def decode(self, indices):
        return ''.join([self.idx_to_token.get(idx, '') for idx in indices
                        if self.idx_to_token.get(idx, '') not in
                        (self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN)])

class PeptideEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, latent_dim, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2,
                            batch_first=True, bidirectional=True)
        self.fc_mu     = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)
    def forward(self, x):
        _, (hidden, _) = self.lstm(self.embedding(x))
        fh = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc_mu(fh), self.fc_logvar(fh)

class PeptideDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, latent_dim, pad_idx):
        super().__init__()
        self.fc_z_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.fc_z_to_cell   = nn.Linear(latent_dim, hidden_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm      = nn.LSTM(embed_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc_out    = nn.Linear(hidden_dim, vocab_size)
    def generate(self, z, sos_idx, eos_idx, max_len):
        bs = z.size(0)
        h  = torch.tanh(self.fc_z_to_hidden(z)).unsqueeze(0)
        c  = torch.tanh(self.fc_z_to_cell(z)).unsqueeze(0)
        cur = torch.full((bs, 1), sos_idx, dtype=torch.long, device=z.device)
        seqs = [[] for _ in range(bs)]; done = [False] * bs
        for _ in range(max_len):
            out, (h, c) = self.lstm(self.embedding(cur), (h, c))
            nxt = self.fc_out(out.squeeze(1)).argmax(dim=-1)
            for i in range(bs):
                if not done[i]:
                    t = nxt[i].item()
                    if t == eos_idx: done[i] = True
                    else: seqs[i].append(t)
            if all(done): break
            cur = nxt.unsqueeze(1)
        return seqs

class PeptideVAE(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, latent_dim,
                 pad_idx, sos_idx, eos_idx):
        super().__init__()
        self.latent_dim = latent_dim
        self.sos_idx    = sos_idx
        self.eos_idx    = eos_idx
        self.encoder = PeptideEncoder(vocab_size, embed_dim, hidden_dim, latent_dim, pad_idx)
        self.decoder = PeptideDecoder(vocab_size, embed_dim, hidden_dim, latent_dim, pad_idx)
    def generate(self, num_samples, max_len, device):
        self.eval()
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim).to(device)
            return self.decoder.generate(z, self.sos_idx, self.eos_idx, max_len)


# ─────────────────────────────────────────────
# 2. EXPANDED KNOWN PEPTIDE DATABASE (30 entries)
# ─────────────────────────────────────────────
KNOWN_PEPTIDES = {
    # Hormones & Metabolic
    "Insulin A-Chain":              "GIVEQCCTSICSLYQLENYCN",
    "Insulin B-Chain":              "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
    "Glucagon":                     "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT",
    "GLP-1 (7-36)":                 "HAEGTFTSDVSSYLEGQAAKEFIAWLVKGR",
    "Oxytocin":                     "CYIQNCPLG",
    "Vasopressin":                  "CYFQNCPRG",
    "Somatostatin-14":              "AGCKNFFWKTFTSC",
    "Substance P":                  "RPKPQQFFGLM",
    "Neuropeptide Y":               "YPSKPDNPGEDAPAEDMARYYSALRHYINLITRQRY",
    # Antimicrobial
    "Melittin":                     "GIGAVLKVLTTGLPALISWIKRKRQQ",
    "Magainin-2":                   "GIGKFLHSAKKFGKAFVGEIMNS",
    "Defensin HNP-1":               "DHYNCVSSGGQCLYSGVPIC",
    "LL-37":                        "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
    "Indolicidin":                  "ILPWKWPWWPWRR",
    "Buforin II":                   "TRSSRAGLQFPVGRVHRLLRK",
    "Cecropin A":                   "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
    "Dermcidin":                    "SSLLEKGLDGAKKAVGGLGKLGKDAVEDLESVGKGAVHDVKDVLDSVSKEAG",
    "Pexiganan":                    "GIGKFLKKAKKFGKAFVKILKK",
    # Structural / Signalling
    "Trp-Cage":                     "NLYIQWLKDGGPSSGRPPPS",
    "BNP-32":                       "SPKMVQGSGCFGRKMDRISSSSGLGCKVLRRH",
    "Angiotensin II":               "DRVYIHPF",
    "Bradykinin":                   "RPPGFSPFR",
    "Endothelin-1":                 "CSCSSLMDKECVYFCHLDIIW",
    # Anticancer / Therapeutic
    "Cilengitide":                  "RGDFV",
    "Thymosin Beta-4":              "SDKPDMAEIEKFDKSKLKKTETQEKNPLPSKETIEQEKQAGES",
    "Enfuvirtide (T-20)":           "YTSLIHSLIEESQNQQEKNEQELLELDKWASLWNWF",
    "Ziconotide":                   "CKGKGAKCSRLMYDCCTGSCRSGKC",
    # Cell-penetrating
    "TAT Peptide":                  "GRKKRRQRRRPQ",
    "Penetratin":                   "RQIKIWFQNRRMKWKK",
    "Polyarginine R9":              "RRRRRRRRR",
}


# ─────────────────────────────────────────────
# 3. ANALYSIS ENGINE
# ─────────────────────────────────────────────
HYDROPHOBIC_AAS = set('VILMFYW')
POSITIVE_AAS    = set('KRH')
NEGATIVE_AAS    = set('DE')

def analyze_peptide(seq):
    # 1. STRICT SANITIZATION: Remove any invisible padding or non-standard characters
    clean_seq = "".join(c for c in str(seq).upper() if c in 'ACDEFGHIKLMNPQRSTVWY')
    
    if len(clean_seq) < 4:
        return None
        
    has_repeats = any(clean_seq[i] == clean_seq[i+1] == clean_seq[i+2] == clean_seq[i+3]
                      for i in range(len(clean_seq) - 3))
                      
    # 2. Fallback default values
    pi, gravy, mw, instability, aa_comp = 7.0, 0.0, 0.0, 0.0, {}

    try:
        # Use the cleaned sequence for Biopython
        analysis    = ProteinAnalysis(clean_seq)
        pi          = analysis.isoelectric_point()
        gravy       = analysis.gravy()
        mw          = analysis.molecular_weight()
        instability = analysis.instability_index()
        aa_comp     = analysis.amino_acids_percent
    except Exception as e:
        # 3. MANUAL FALLBACK: If Biopython still fails, calculate manually
        print(f"Biopython exception on {clean_seq}: {e}") # Log error to console
        
        # Manual MW (sum of monoisotopic masses minus water for peptide bonds)
        mw_weights = {'A': 89.09, 'R': 174.20, 'N': 132.12, 'D': 133.10, 'C': 121.16,
                      'E': 147.13, 'Q': 146.15, 'G': 75.07, 'H': 155.16, 'I': 131.18,
                      'L': 131.18, 'K': 146.19, 'M': 149.21, 'F': 165.19, 'P': 115.13,
                      'S': 105.09, 'T': 119.12, 'W': 204.23, 'Y': 181.19, 'V': 117.15}
        mw = sum(mw_weights.get(aa, 0) for aa in clean_seq) - (18.015 * (len(clean_seq) - 1))
        
        # Manual GRAVY (Kyte-Doolittle scale)
        kd_scale = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
                    'E': -3.5, 'Q': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
                    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
                    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
        gravy = sum(kd_scale.get(aa, 0) for aa in clean_seq) / len(clean_seq)
        
        # Safe default for instability if calculation fails
        instability = 35.0 

    # Homology against 30-peptide database
    homology = []
    for name, known_seq in KNOWN_PEPTIDES.items():
        sim = difflib.SequenceMatcher(None, clean_seq, known_seq).ratio() * 100
        homology.append((name, round(sim, 1)))
    homology.sort(key=lambda x: x[1], reverse=True)

    highest_sim = homology[0][1] if homology else 0
    novelty     = max(0.0, 100.0 - highest_sim)

    # Composite drug-likeness score (5 components, each 0–20)
    s_novelty = min(20, novelty / 5)
    s_stability = max(0, 20 - (instability - 40) * 0.3) if instability > 40 else 20
    length = len(clean_seq)
    s_length = 20 if 10 <= length <= 35 else max(0, 20 - abs(length - 22) * 0.8)
    s_charge = 20 if 4 <= pi <= 11 else max(0, 20 - abs(pi - 7.5) * 2)
    s_hydro = max(0, 20 - abs(gravy) * 8)

    composite_score = round(s_novelty + s_stability + s_length + s_charge + s_hydro, 1)

    return {
        "sequence":          clean_seq,
        "length":            length,
        "has_forbidden_motif": has_repeats,
        "pi":                pi,
        "gravy":             gravy,
        "mw":                mw,
        "instability":       instability,
        "aa_comp":           aa_comp,
        "homology":          homology[:8],
        "novelty":           novelty,
        "composite_score":   composite_score,
        "score_breakdown": {
            "Novelty":        round(s_novelty, 1),
            "Stability":      round(s_stability, 1),
            "Length":         round(s_length, 1),
            "Charge":         round(s_charge, 1),
            "Hydrophobicity": round(s_hydro, 1),
        }
    }


# ─────────────────────────────────────────────
# 4. CLAUDE API — intelligent report generation
# ─────────────────────────────────────────────
def generate_ai_report(peptide_data):
    """Call Claude claude-sonnet-4-20250514 to write the scientific application report."""
    prompt = f"""You are an expert medicinal chemist and peptide drug designer.
Analyse this AI-generated peptide and write a concise, scientifically rigorous report.

PEPTIDE DATA:
Sequence       : {peptide_data['sequence']}
Length         : {peptide_data['length']} amino acids
Molecular Weight: {peptide_data['mw']:.2f} Da
Isoelectric Point (pI): {peptide_data['pi']:.2f}
GRAVY (hydrophobicity): {peptide_data['gravy']:.3f}
Instability Index: {peptide_data['instability']:.2f}
Novelty Score  : {peptide_data['novelty']:.1f}%
Composite Drug-likeness Score: {peptide_data['composite_score']}/100
Closest known peptide: {peptide_data['homology'][0][0]} ({peptide_data['homology'][0][1]:.1f}% similarity)
Second closest: {peptide_data['homology'][1][0]} ({peptide_data['homology'][1][1]:.1f}% similarity)

Write EXACTLY the following four sections. Be specific, precise, and scientific.
Do not use generic filler language. Base every claim on the numbers above.

## Functional Classification
One paragraph (3–4 sentences). Based on pI and GRAVY, classify this peptide 
(antimicrobial, hormone analog, delivery vector, enzyme inhibitor, etc.) and 
explain the physicochemical reasoning. Compare to its closest known relative.

## Mechanism of Action Hypothesis
One paragraph (3–4 sentences). Propose a plausible mechanism of action at the 
molecular level. Reference specific residue properties (cationic charge, 
hydrophobic core, amphipathic structure) as appropriate.

## Drug Development Assessment
One paragraph (3–4 sentences). Assess synthesisability, stability, and 
bioavailability. Mention cold-chain requirements based on instability index.
Note any concerns with the sequence composition.

## Next Steps for Validation
A concise list of 3–4 specific experimental assays this peptide should undergo 
(e.g., MIC assay, receptor binding, cell viability, CD spectroscopy).
Format each as a bullet point starting with the assay name in bold.
"""
    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"Content-Type": "application/json"},
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 1000,
                "messages": [{"role": "user", "content": prompt}]
            },
            timeout=30
        )
        if resp.status_code == 200:
            data = resp.json()
            return data["content"][0]["text"]
        else:
            return None
    except Exception:
        return None


# ─────────────────────────────────────────────
# 5. IUPAC NAME GENERATOR
# ─────────────────────────────────────────────
AA_IUPAC = {
    'A': 'Ala', 'C': 'Cys', 'D': 'Asp', 'E': 'Glu', 'F': 'Phe',
    'G': 'Gly', 'H': 'His', 'I': 'Ile', 'K': 'Lys', 'L': 'Leu',
    'M': 'Met', 'N': 'Asn', 'P': 'Pro', 'Q': 'Gln', 'R': 'Arg',
    'S': 'Ser', 'T': 'Thr', 'V': 'Val', 'W': 'Trp', 'Y': 'Tyr'
}

AA_FULL_IUPAC = {
    'A': 'alanyl', 'C': 'cysteinyl', 'D': 'aspartyl', 'E': 'glutamyl',
    'F': 'phenylalanyl', 'G': 'glycyl', 'H': 'histidyl', 'I': 'isoleucyl',
    'K': 'lysyl', 'L': 'leucyl', 'M': 'methionyl', 'N': 'asparaginyl',
    'P': 'prolyl', 'Q': 'glutaminyl', 'R': 'arginyl', 'S': 'seryl',
    'T': 'threonyl', 'V': 'valyl', 'W': 'tryptophyl', 'Y': 'tyrosyl'
}

def generate_iupac_name(seq):
    """
    Generate the systematic IUPAC peptide name.
    For peptides ≤15 AA: full systematic name (N→C direction, -yl prefix except last).
    For longer peptides: abbreviated three-letter code name + empirical formula.
    """
    if not seq:
        return "Unknown"

    # Empirical formula from residue masses
    residue_atoms = {
        'A': (3,7,1,2,0), 'C': (3,7,1,2,1), 'D': (4,7,1,4,0), 'E': (5,9,1,4,0),
        'F': (9,11,1,2,0), 'G': (2,5,1,2,0), 'H': (6,9,3,2,0), 'I': (6,13,1,2,0),
        'K': (6,14,2,2,0), 'L': (6,13,1,2,0), 'M': (5,11,1,2,1), 'N': (4,8,2,3,0),
        'P': (5,9,1,2,0), 'Q': (5,10,2,3,0), 'R': (6,14,4,2,0), 'S': (3,7,1,3,0),
        'T': (4,9,1,3,0), 'V': (5,11,1,2,0), 'W': (11,12,2,2,0), 'Y': (9,11,1,3,0)
    }
    C = H = N = O = S = 0
    for aa in seq:
        if aa in residue_atoms:
            c, h, n, o, s = residue_atoms[aa]
            C += c; H += h; N += n; O += o; S += s
    # Add water for free termini
    H += 2; O += 1
    formula = f"C{C}H{H}N{N}O{O}" + (f"S{S}" if S > 0 else "")

    three_letter = "-".join(AA_IUPAC.get(aa, aa) or aa for aa in seq)

    if len(seq) <= 12:
        # Full systematic IUPAC name: all residues as -yl except the C-terminal
        parts = [AA_FULL_IUPAC.get(aa, aa) for aa in seq[:-1]]
        parts = [p for p in parts if p is not None]
        last_aa = AA_IUPAC.get(seq[-1], seq[-1]) or seq[-1]
        last  = last_aa.lower() + "ine"
        # Fix known exceptions
        last_fixes = {
            'alanine': 'alanine', 'glycine': 'glycine', 'proline': 'proline',
            'lysine': 'lysine', 'arginine': 'arginine', 'histidine': 'histidine',
            'cysteine': 'cysteine', 'methionine': 'methionine',
            'threonine': 'threonine', 'serine': 'serine',
            'tyrosine': 'tyrosine', 'tryptophane': 'tryptophan',
            'valine': 'valine', 'leucine': 'leucine', 'isoleucine': 'isoleucine',
            'phenylalanine': 'phenylalanine', 'aspartate': 'aspartic acid',
            'glutamate': 'glutamic acid', 'asparaginine': 'asparagine',
            'glutaminine': 'glutamine',
        }
        c_term_aa = seq[-1]
        c_term_full = {
            'A': 'alanine', 'C': 'cysteine', 'D': 'aspartic acid', 'E': 'glutamic acid',
            'F': 'phenylalanine', 'G': 'glycine', 'H': 'histidine', 'I': 'isoleucine',
            'K': 'lysine', 'L': 'leucine', 'M': 'methionine', 'N': 'asparagine',
            'P': 'proline', 'Q': 'glutamine', 'R': 'arginine', 'S': 'serine',
            'T': 'threonine', 'V': 'valine', 'W': 'tryptophan', 'Y': 'tyrosine'
        }
        systematic = "-".join(parts) + "-" + c_term_full.get(c_term_aa, "amino acid")
        return {
            "systematic": systematic.capitalize(),
            "three_letter": three_letter,
            "formula": formula,
            "type": "full"
        }
    else:
        return {
            "systematic": None,
            "three_letter": three_letter[:80] + ("..." if len(three_letter) > 80 else ""),
            "formula": formula,
            "type": "abbreviated"
        }


# ─────────────────────────────────────────────
# 6. SKELETAL STRUCTURE (SVG 2D)
# ─────────────────────────────────────────────
AA_COLORS = {
    # Hydrophobic - warm
    'A': '#f97316', 'V': '#f97316', 'L': '#f97316', 'I': '#f97316',
    'M': '#f59e0b', 'F': '#f59e0b', 'W': '#b45309', 'P': '#d97706',
    # Polar - cool
    'S': '#06b6d4', 'T': '#06b6d4', 'C': '#0891b2', 'Y': '#0e7490',
    'N': '#67e8f9', 'Q': '#67e8f9',
    # Positive - purple
    'K': '#a78bfa', 'R': '#7c3aed', 'H': '#8b5cf6',
    # Negative - pink
    'D': '#f472b6', 'E': '#ec4899',
    # Special
    'G': '#94a3b8',
}

def generate_skeletal_svg(seq, width=700, height=160):
    """
    Render a 2D skeletal backbone diagram of the peptide.
    Each residue is a labelled circle connected by bonds.
    Zigzag backbone mimics a simplified structural formula.
    """
    if not seq:
        return ""

    n       = len(seq)
    margin  = 40
    spacing = min(52, (width - 2 * margin) / max(n, 1))
    cx_start = margin + spacing / 2

    # Build zigzag y positions
    zig_amp = 18
    mid_y   = height / 2

    nodes = []
    for i, aa in enumerate(seq):
        x = cx_start + i * spacing
        y = mid_y + (zig_amp if i % 2 == 1 else -zig_amp)
        nodes.append((x, y, aa))

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'style="background:#0a0e1a;border-radius:10px;border:1px solid #1e2d4a;">'
    ]

    # Draw bonds
    for i in range(len(nodes) - 1):
        x1, y1, _ = nodes[i]
        x2, y2, _ = nodes[i + 1]
        svg_parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#334155" stroke-width="2.5" stroke-linecap="round"/>'
        )
        # Peptide bond double line indicator (offset slightly)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        svg_parts.append(
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="2" fill="#1e3a5f"/>'
        )

    # Draw N and C terminus labels
    if nodes:
        x0, y0, _ = nodes[0]
        svg_parts.append(
            f'<text x="{x0 - 16:.1f}" y="{y0 + 4:.1f}" '
            f'font-size="10" fill="#64748b" font-family="JetBrains Mono">H₂N</text>'
        )
        xn, yn, _ = nodes[-1]
        svg_parts.append(
            f'<text x="{xn + 8:.1f}" y="{yn + 4:.1f}" '
            f'font-size="10" fill="#64748b" font-family="JetBrains Mono">COOH</text>'
        )

    # Draw residue circles
    r = min(16, spacing * 0.38)
    for i, (x, y, aa) in enumerate(nodes):
        color = AA_COLORS.get(aa, '#64748b')
        # Outer glow ring
        svg_parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 3:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="0.8" opacity="0.3"/>'
        )
        # Main circle
        svg_parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" '
            f'fill="#0f1629" stroke="{color}" stroke-width="1.8"/>'
        )
        # Residue label
        font_size = max(8, min(11, r * 0.85))
        svg_parts.append(
            f'<text x="{x:.1f}" y="{y + font_size * 0.38:.1f}" '
            f'text-anchor="middle" font-size="{font_size:.0f}" '
            f'fill="{color}" font-family="JetBrains Mono" font-weight="600">{aa}</text>'
        )
        # Position number below every 5th residue
        if (i + 1) % 5 == 0 or i == 0:
            label_y = y + r + 14 if y > mid_y else y - r - 6
            svg_parts.append(
                f'<text x="{x:.1f}" y="{label_y:.1f}" '
                f'text-anchor="middle" font-size="8" fill="#475569" '
                f'font-family="JetBrains Mono">{i + 1}</text>'
            )

    svg_parts.append('</svg>')
    return "\n".join(svg_parts)


# ─────────────────────────────────────────────
# 7. 3D STRUCTURE
# ─────────────────────────────────────────────
def get_3d_structure(sequence):
    try:
        resp = requests.post(
            "https://api.esmatlas.com/foldSequence/v1/pdb/",
            data=sequence.strip().upper(),
            timeout=20
        )
        if resp.status_code == 200:
            return resp.text
    except Exception:
        pass
    return None


# ─────────────────────────────────────────────
# 8. HISTORY — persist to JSON file
# ─────────────────────────────────────────────
HISTORY_FILE = "peptide_history.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return []

def save_to_history(peptide_data):
    history = load_history()
    entry = {
        "sequence":        peptide_data["sequence"],
        "length":          peptide_data["length"],
        "pi":              round(peptide_data["pi"], 2),
        "gravy":           round(peptide_data["gravy"], 3),
        "mw":              round(peptide_data["mw"], 2),
        "instability":     round(peptide_data["instability"], 2),
        "novelty":         round(peptide_data["novelty"], 1),
        "composite_score": peptide_data["composite_score"],
        "top_homology":    peptide_data["homology"][0][0] if peptide_data["homology"] else "—",
        "timestamp":       datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    # Avoid duplicates
    if not any(h["sequence"] == entry["sequence"] for h in history):
        history.insert(0, entry)
        history = history[:50]  # keep last 50
        try:
            with open(HISTORY_FILE, "w") as f:
                json.dump(history, f, indent=2)
        except Exception:
            pass


# ─────────────────────────────────────────────
# 9. SESSION STATE INIT
# ─────────────────────────────────────────────
for key in ['generated_candidate', 'ai_report', 'iupac_data',
            'skeletal_svg', 'all_passed']:
    if key not in st.session_state:
        st.session_state[key] = None


# ─────────────────────────────────────────────
# 10. LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    tokenizer = PeptideTokenizer()
    device    = torch.device("cpu")
    model     = PeptideVAE(
        tokenizer.vocab_size, 128, 256, 32,
        tokenizer.pad_idx, tokenizer.sos_idx, tokenizer.eos_idx
    ).to(device)
    ckpt = torch.load("best_model_v2.pt", map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    return model, tokenizer, device


# ─────────────────────────────────────────────
# 11. APP HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style="padding:24px 0 8px;">
  <div style="font-size:28px;font-weight:700;letter-spacing:-0.02em;color:#e2e8f0;">
    🧬 AI Peptide GenAI Studio
  </div>
  <div style="font-size:14px;color:#64748b;margin-top:4px;">
    Variational Autoencoder · Generative Drug Discovery Pipeline
  </div>
</div>
""", unsafe_allow_html=True)

try:
    model, tokenizer, device = load_model()
except Exception as e:
    st.error(f"❌ Cannot load model weights — {e}")
    st.info("Place `best_model_v2.pt` in the same folder as `app.py` and restart.")
    st.stop()


# ─────────────────────────────────────────────
# 12. SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.markdown("### 🔬 Lab Constraints")
len_range    = st.sidebar.slider("Length (AA)",         5,    50,   (10, 30))
pi_range     = st.sidebar.slider("Isoelectric point (pI)", 0.0, 14.0, (4.0, 10.0))
gravy_range  = st.sidebar.slider("Hydrophobicity (GRAVY)", -3.0, 3.0, (-1.5, 1.5))
block_motifs = st.sidebar.checkbox("Block forbidden motifs (4+ repeats)", value=True)
batch_size   = st.sidebar.number_input("Generation batch size", 10, 1000, 100)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 AI Report")
use_ai = st.sidebar.checkbox("Generate report ", value=True)
st.sidebar.caption("Requires internet. Falls back to rule-based if API unavailable.")

if st.sidebar.button("⚡ Generate & Screen", type="primary", use_container_width=True):
    with st.spinner("VAE generating sequences..."):
        raw_indices = model.generate(batch_size, 52, device)

    with st.spinner("Screening against lab constraints..."):
        passed = []
        for idxs in raw_indices:
            s   = tokenizer.decode(idxs)
            stt = analyze_peptide(s)
            if stt is None:
                continue
            length_ok = len_range[0]   <= stt["length"]      <= len_range[1]
            pi_ok     = pi_range[0]    <= stt["pi"]           <= pi_range[1]
            gravy_ok  = gravy_range[0] <= stt["gravy"]        <= gravy_range[1]
            motif_ok  = not (block_motifs and stt["has_forbidden_motif"])
            if length_ok and pi_ok and gravy_ok and motif_ok:
                passed.append(stt)

    if passed:
        # ── SELECT BEST by composite score ──
        best = max(passed, key=lambda x: x["composite_score"])
        st.session_state.generated_candidate = best
        st.session_state.all_passed          = passed

        # Pre-compute IUPAC and SVG
        st.session_state.iupac_data    = generate_iupac_name(best["sequence"])
        st.session_state.skeletal_svg  = generate_skeletal_svg(best["sequence"])
        st.session_state.ai_report     = None   # reset — fetch lazily in tab

        save_to_history(best)

        st.sidebar.success(
            f"✅ {len(passed)} passed · Best score: {best['composite_score']}/100"
        )
    else:
        st.session_state.generated_candidate = None
        st.session_state.all_passed          = []
        st.sidebar.error("⚠️ No sequences passed all constraints. Try widening sliders.")


# ─────────────────────────────────────────────
# 13. MAIN TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🧪 Molecule Profile",
    "📑 Scientific Report",
    "📐 Structure Viewer",
    "🕰 History"
])

# ══════════════════════════════════════════════
# TAB 1 — MOLECULE PROFILE
# ══════════════════════════════════════════════
with tab1:
    if not st.session_state.generated_candidate:
        st.info("👈 Set constraints in the sidebar and click **Generate & Screen**.")
    else:
        best = st.session_state.generated_candidate

        # Sequence display
        st.markdown("#### Target sequence")
        st.markdown(
            f'<div class="sequence-box">{best["sequence"]}</div>',
            unsafe_allow_html=True
        )

        # Drug-likeness composite score
        score = best["composite_score"]
        bar_w = int(score)
        st.markdown(f"""
        <div style="margin:14px 0 8px;">
          <div style="font-size:12px;color:#64748b;margin-bottom:6px;">
            COMPOSITE DRUG-LIKENESS SCORE
          </div>
          <div style="font-size:32px;font-weight:700;color:#38bdf8;
                      font-family:'JetBrains Mono',monospace;line-height:1;">
            {score}<span style="font-size:16px;color:#475569;">/100</span>
          </div>
          <div class="score-bar-bg" style="margin-top:8px;width:100%;">
            <div class="score-bar" style="width:{bar_w}%;"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Score breakdown
        breakdown = best["score_breakdown"]
        cols = st.columns(5)
        labels = list(breakdown.keys())
        for i, col in enumerate(cols):
            lbl = labels[i]
            val = breakdown[lbl]
            col.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">{lbl}</div>
              <div class="metric-value">{val}</div>
              <div class="metric-sub">/ 20</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Chemical properties grid
        st.markdown("#### Physicochemical properties")
        c1, c2, c3 = st.columns(3)
        props = [
            ("Length",          f"{best['length']} AA",       "therapeutic range 5–50"),
            ("Molecular Weight", f"{best['mw']:.1f} Da",       "peptide: 500–6000 Da typical"),
            ("pI",              f"{best['pi']:.2f}",           "neutral=7.4 | basic>7.4 | acidic<7.4"),
            ("GRAVY",           f"{best['gravy']:.3f}",        "+ve = hydrophobic | −ve = hydrophilic"),
            ("Instability Index",f"{best['instability']:.1f}", "<40 = stable | >40 = degrades fast"),
            ("Novelty Score",   f"{best['novelty']:.1f}%",     "vs 30 reference peptides"),
        ]
        for i, (lbl, val, sub) in enumerate(props):
            col = [c1, c2, c3][i % 3]
            col.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">{lbl}</div>
              <div class="metric-value">{val}</div>
              <div class="metric-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

        # Stability badge
        if best['instability'] < 40:
            badge = '<span class="badge badge-stable">● In vitro stable</span>'
        else:
            badge = '<span class="badge badge-unstable">● Unstable in vitro</span>'

        if best['pi'] > 8.0 and best['gravy'] > 0:
            func_badge = '<span class="badge badge-amp">● AMP candidate</span>'
        elif best['pi'] < 6.0 and best['gravy'] < 0:
            func_badge = '<span class="badge badge-delivery">● Delivery vector</span>'
        else:
            func_badge = '<span class="badge badge-neutral">● Hormone analog / neutral</span>'

        st.markdown(
            f'<div style="margin-top:8px;">{badge} &nbsp; {func_badge}</div>',
            unsafe_allow_html=True
        )

        st.markdown("---")

        # Skeletal structure
        st.markdown("#### 2D Skeletal backbone")
        st.markdown(
            f'<div style="overflow-x:auto;">{st.session_state.skeletal_svg}</div>',
            unsafe_allow_html=True
        )
        # Colour legend
        legend_items = [
            ("#f97316", "Hydrophobic (A/V/L/I/P)"),
            ("#f59e0b", "Aromatic (F/M/W)"),
            ("#06b6d4", "Polar uncharged (S/T/C/N/Q/Y)"),
            ("#a78bfa", "Positive (K/R/H)"),
            ("#f472b6", "Negative (D/E)"),
            ("#94a3b8", "Glycine (G)"),
        ]
        leg_html = '<div style="display:flex;flex-wrap:wrap;gap:14px;margin-top:8px;">'
        for color, label in legend_items:
            leg_html += (
                f'<div style="display:flex;align-items:center;gap:5px;">'
                f'<div style="width:10px;height:10px;border-radius:50%;'
                f'background:{color};"></div>'
                f'<span style="font-size:11px;color:#64748b;">{label}</span></div>'
            )
        leg_html += '</div>'
        st.markdown(leg_html, unsafe_allow_html=True)

        st.markdown("---")

        # IUPAC nomenclature
        st.markdown("#### IUPAC nomenclature")
        iupac = st.session_state.iupac_data
        if iupac and isinstance(iupac, dict):
            st.markdown(f"""
            <div class="iupac-box">
              <div style="font-size:10px;color:#475569;margin-bottom:6px;">
                EMPIRICAL FORMULA
              </div>
              <div style="font-size:14px;color:#7dd3fc;margin-bottom:12px;">
                {iupac.get('formula', 'N/A')}
              </div>
              <div style="font-size:10px;color:#475569;margin-bottom:6px;">
                THREE-LETTER CODE NAME
              </div>
              <div style="font-size:12px;color:#94a3b8;margin-bottom:12px;
                          line-height:1.7;">
                {iupac.get('three_letter', 'N/A')}
              </div>
              {'<div style="font-size:10px;color:#475569;margin-bottom:6px;">SYSTEMATIC IUPAC NAME</div><div style="font-size:12px;color:#a5f3fc;line-height:1.7;">' + (iupac.get("systematic") or "") + "</div>" if iupac.get("systematic") else '<div style="font-size:11px;color:#475569;font-style:italic;">Sequence exceeds 12 residues — systematic name abbreviated to three-letter code above.</div>'}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown('<div style="font-size:11px;color:#475569;font-style:italic;">IUPAC data not available.</div>', unsafe_allow_html=True)

        st.markdown("---")

        # Homology chart
        st.markdown("#### Homology against 30 reference peptides")
        for name, pct in best["homology"]:
            bar_color = "#06b6d4" if pct < 40 else "#f59e0b" if pct < 70 else "#f87171"
            st.markdown(f"""
            <div class="homology-bar">
              <div class="homology-name">{name}</div>
              <div class="homology-track">
                <div class="homology-fill" style="width:{pct}%;background:{bar_color};"></div>
              </div>
              <div class="homology-pct">{pct}%</div>
            </div>
            """, unsafe_allow_html=True)

        # All passing candidates summary
        if st.session_state.all_passed and len(st.session_state.all_passed) > 1:
            with st.expander(
                f"View all {len(st.session_state.all_passed)} passing candidates"
            ):
                for i, p in enumerate(
                    sorted(st.session_state.all_passed,
                           key=lambda x: x["composite_score"], reverse=True)[:15]
                ):
                    marker = " ← **best**" if i == 0 else ""
                    st.markdown(
                        f"`{p['sequence']}` — score **{p['composite_score']}** "
                        f"| pI {p['pi']:.2f} | GRAVY {p['gravy']:.3f} "
                        f"| novelty {p['novelty']:.1f}%{marker}"
                    )


# ══════════════════════════════════════════════
# TAB 2 — SCIENTIFIC REPORT
# ══════════════════════════════════════════════
with tab2:
    if not st.session_state.generated_candidate:
        st.info("Generate a molecule first.")
    else:
        best = st.session_state.generated_candidate

        # Fetch AI report if not yet generated
        if st.session_state.ai_report is None and use_ai:
            with st.spinner("Claude is writing the scientific report..."):
                st.session_state.ai_report = generate_ai_report(best)

        # Build report header
        ts  = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        iupac = st.session_state.iupac_data

        report_header = f"""# 🧬 AI-Generated Peptide Analysis Report
**Sequence:** `{best['sequence']}`
**Generated:** {ts}
**Status:** ✅ Passed all laboratory screening criteria
**Composite Drug-likeness Score:** {best['composite_score']} / 100

---

### 1. Molecular Identity & Nomenclature
- **Empirical Formula:** {iupac['formula'] if iupac else 'N/A'}
- **Three-letter code:** {iupac['three_letter'][:60] if iupac else 'N/A'}{"..." if iupac and len(iupac['three_letter']) > 60 else ""}
- **Molecular Weight:** {best['mw']:.2f} Da
- **Sequence Length:** {best['length']} amino acids

---

### 2. Physicochemical Profile
| Property | Value | Interpretation |
|---|---|---|
| Isoelectric Point (pI) | {best['pi']:.2f} | {'Basic / cationic at pH 7.4' if best['pi'] > 7.4 else 'Acidic / anionic at pH 7.4'} |
| GRAVY Hydrophobicity | {best['gravy']:.3f} | {'Hydrophobic' if best['gravy'] > 0 else 'Hydrophilic'} character |
| Instability Index | {best['instability']:.2f} | {'In vitro stable (< 40)' if best['instability'] < 40 else 'Unstable in solution (> 40)'} |
| Novelty Score | {best['novelty']:.1f}% | vs 30 biologically active reference peptides |

---

### 3. Homology Analysis (Top 5 Reference Matches)
"""
        for name, pct in best["homology"][:5]:
            report_header += f"- **{name}:** {pct:.1f}% sequence similarity\n"

        report_header += "\n---\n\n"

        # AI or rule-based body
        if st.session_state.ai_report:
            report_body = st.session_state.ai_report
        else:
            # Fallback rule-based (richer than before)
            if best['pi'] > 8.0 and best['gravy'] > 0:
                func = (
                    "This peptide exhibits a cationic charge at physiological pH "
                    f"(pI={best['pi']:.2f}) combined with a positive GRAVY score "
                    f"({best['gravy']:.3f}), a hallmark of antimicrobial peptides (AMPs). "
                    "AMPs with this profile typically disrupt bacterial membranes through "
                    "electrostatic attraction followed by membrane insertion. The closest "
                    f"reference match ({best['homology'][0][0]}, {best['homology'][0][1]:.1f}% "
                    "similarity) supports this classification."
                )
                moa  = (
                    "The proposed mechanism involves initial electrostatic binding to "
                    "negatively-charged lipopolysaccharides on gram-negative bacterial "
                    "outer membranes, followed by insertion of the hydrophobic face into "
                    "the lipid bilayer, leading to pore formation and membrane depolarisation."
                )
                next_steps = [
                    "**MIC assay** against E. coli ATCC 25922 and S. aureus ATCC 29213",
                    "**Haemolysis assay** (human erythrocytes, 0–128 μg/mL) for selectivity index",
                    "**CD spectroscopy** in SDS micelles to confirm amphipathic helix formation",
                    "**Membrane permeabilisation** assay using SYTOX Green fluorescent dye",
                ]
            elif best['pi'] < 6.0 and best['gravy'] < 0:
                func = (
                    f"With an acidic pI of {best['pi']:.2f} and negative GRAVY score "
                    f"({best['gravy']:.3f}), this peptide is highly hydrophilic with excellent "
                    "predicted aqueous solubility. This profile is characteristic of peptides "
                    "that circulate stably in blood plasma and are amenable to receptor-mediated "
                    "endocytosis or enzyme inhibition."
                )
                moa  = (
                    "The high hydrophilicity and anionic character suggest this peptide may act "
                    "as a competitive inhibitor of serine or metalloprotease active sites, or "
                    "as a ligand for positively-charged receptor binding domains. Its solubility "
                    "profile supports intravenous formulation."
                )
                next_steps = [
                    "**Protease inhibition assay** (trypsin, elastase) IC₅₀ determination",
                    "**Plasma stability assay** — incubation in human plasma at 37°C, HPLC analysis",
                    "**Receptor binding** — SPR (surface plasmon resonance) against target protein",
                    "**Cell viability** — MTT assay on HEK293 and Caco-2 cell lines",
                ]
            else:
                func = (
                    f"With a near-neutral pI of {best['pi']:.2f} and moderate GRAVY score "
                    f"({best['gravy']:.3f}), this peptide is predicted to circulate stably in "
                    "the bloodstream without immune triggering. This profile is characteristic "
                    "of peptide hormone analogs and metabolic regulators."
                )
                moa  = (
                    "The neutral charge profile allows interaction with both polar and hydrophobic "
                    "receptor binding pockets. The sequence may adopt a defined secondary structure "
                    "(beta-turn or short helix) that presents key pharmacophore residues for "
                    "receptor engagement."
                )
                next_steps = [
                    "**Receptor binding screen** — radiometric or fluorescence displacement assay",
                    "**GPCR activation panel** — HTRF-based cAMP assay across peptide hormone receptors",
                    "**Proteolytic stability** — incubation with pepsin, trypsin, chymotrypsin",
                    "**CD spectroscopy** — secondary structure in aqueous and membrane-mimetic media",
                ]

            stab_note = (
                "demonstrates exceptional in vitro stability (instability index "
                f"{best['instability']:.1f} < 40) and may be formulated as a "
                "shelf-stable lyophilised powder."
                if best['instability'] < 40 else
                f"has an instability index of {best['instability']:.1f} (>40), "
                "indicating susceptibility to rapid proteolytic degradation. "
                "Cold-chain storage and protease inhibitor co-formulation are recommended."
            )

            next_steps_md = "\n".join(f"- {s}" for s in next_steps)

            report_body = f"""### 4. Functional Classification
{func}

---

### 5. Mechanism of Action Hypothesis
{moa}

---

### 6. Drug Development Assessment
This peptide {stab_note} With a molecular weight of {best['mw']:.1f} Da, it falls within the synthesisable peptide range for solid-phase peptide synthesis (SPPS). The novelty score of {best['novelty']:.1f}% confirms minimal overlap with known clinical peptides, suggesting IP freedom for further development.

---

### 7. Recommended Experimental Validation
{next_steps_md}

---

### 8. Generative AI Metrics
- **Composite Drug-likeness Score:** {best['composite_score']} / 100
- **Novelty Score:** {best['novelty']:.1f}% (distance from 30 reference peptides)
- **Closest structural relative:** {best['homology'][0][0]} ({best['homology'][0][1]:.1f}% similarity)

**Conclusion:** The VAE has generated a novel peptide with a {best['novelty']:.1f}% novelty score against a curated database of 30 biologically active reference peptides. The composite drug-likeness score of {best['composite_score']}/100 reflects balanced physicochemical properties suitable for further preclinical investigation.
"""

        full_report = report_header + report_body

        # Render the text report in the UI
        st.markdown(full_report)

        st.divider()

        # --- PREPARE RICH HTML DOWNLOAD ---
        # Escape any backticks in the markdown so it doesn't break the JS script
        safe_md = full_report.replace('`', '\\`').replace('$', '\\$')
        
        # Get the SVG string safely
        svg_diagram = st.session_state.skeletal_svg if st.session_state.skeletal_svg else "<i>No structure generated</i>"
        
        html_report = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Peptide Report - {best['sequence'][:6]}</title>
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <style>
        body {{ font-family: 'Inter', system-ui, sans-serif; background: #0a0e1a; color: #e2e8f0; max-width: 850px; margin: 40px auto; padding: 20px; line-height: 1.6; }}
        h1, h2, h3 {{ color: #38bdf8; border-bottom: 1px solid #1e2d4a; padding-bottom: 8px; }}
        hr {{ border: 0; border-bottom: 1px solid #1e2d4a; margin: 30px 0; }}
        code {{ background: #0f1629; padding: 2px 6px; border-radius: 4px; color: #a5f3fc; font-family: monospace; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #1e2d4a; padding: 12px; text-align: left; }}
        th {{ background: #0f1629; color: #94a3b8; }}
        .svg-container {{ background: #0f1629; padding: 20px; border-radius: 10px; border: 1px solid #1e2d4a; margin-top: 20px; text-align: center; overflow-x: auto; }}
    </style>
</head>
<body>
    <div id="md-content"></div>
    
    <div class="svg-container">
        <h3 style="text-align: left; margin-top: 0; border: none;">9. 2D Skeletal Structure</h3>
        {svg_diagram}
    </div>

    <script>
        const markdownText = `{safe_md}`;
        document.getElementById('md-content').innerHTML = marked.parse(markdownText);
    </script>
</body>
</html>
"""

        st.download_button(
            label="📄 Download Rich HTML Report (.html)",
            data=html_report,
            file_name=f"PeptideReport_{best['sequence'][:6]}_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.html",
            mime="text/html",
            use_container_width=True
        )
# ══════════════════════════════════════════════
# TAB 3 — STRUCTURE VIEWER
# ══════════════════════════════════════════════
with tab3:
    if not st.session_state.generated_candidate:
        st.info("Generate a molecule first.")
    else:
        best = st.session_state.generated_candidate
        seq  = best["sequence"]

        st.markdown("#### 2D Skeletal backbone")
        st.markdown(
            f'<div style="overflow-x:auto;">'
            f'{generate_skeletal_svg(seq, width=900, height=180)}</div>',
            unsafe_allow_html=True
        )

        st.markdown("---")
        st.markdown("#### 3D predicted structure (ESMFold)")

        with st.spinner("Predicting 3D fold via Meta ESMFold API..."):
            pdb = get_3d_structure(seq)

        if not pdb:
            st.warning(
                "⚠️ ESMFold API unavailable — loading reference structure (1CRN crambin)."
            )
            try:
                pdb = requests.get(
                    "https://files.rcsb.org/download/1CRN.pdb", timeout=10
                ).text
            except Exception:
                pdb = None

        if pdb:
            # Style selector
            style_choice = st.radio(
                "Visualisation style",
                ["Stick + Sphere", "Cartoon"],
                horizontal=True
            )
            style_map = {
                "Stick + Sphere": {'stick': {'radius': 0.15},
                                   'sphere': {'colorscheme': 'Jmol', 'scale': 0.3}},
                "Cartoon":        {'cartoon': {'color': 'spectrum'}},
                "Surface":        {'surface': {'opacity': 0.7, 'colorscheme': 'Jmol'}},
            }
            v = py3Dmol.view(width=860, height=520)
            v.addModel(pdb, "pdb")
            v.setStyle(style_map[style_choice])
            v.zoomTo()
            v.spin(True)
            v.setBackgroundColor('#0a0e1a')
            components.html(v._make_html(), height=530)

            st.markdown("""
**Atom colour legend (Jmol standard):**
⬛ Gray = Carbon · 🔵 Blue = Nitrogen · 🔴 Red = Oxygen · 🟡 Yellow = Sulfur
            """)
        else:
            st.error("Could not load any structure. Check internet connection.")


# ══════════════════════════════════════════════
# TAB 4 — HISTORY
# ══════════════════════════════════════════════
# ══════════════════════════════════════════════
# TAB 4 — HISTORY
# ══════════════════════════════════════════════
with tab4:
    history = load_history()

    if not history:
        st.info("No history yet. Generate molecules to build your log.")
    else:
        st.markdown(f"#### Generation history &nbsp; ({len(history)} molecules)")

        # Summary stats
        scores    = [h["composite_score"] for h in history]
        novelties = [h["novelty"] for h in history]
        col1, col2, col3 = st.columns(3)
        col1.metric("Total generated", len(history))
        col2.metric("Avg composite score", f"{sum(scores)/len(scores):.1f}")
        col3.metric("Avg novelty", f"{sum(novelties)/len(novelties):.1f}%")

        st.markdown("---")

        # History table
        for i, h in enumerate(history):
            score_color = (
                "#4ade80" if h["composite_score"] >= 70 else
                "#facc15" if h["composite_score"] >= 50 else "#f87171"
            )
            
            # Create a 2-column layout: one for the card, one for the button
            c_card, c_btn = st.columns([6, 1])
            
            with c_card:
                st.markdown(f"""
                <div class="history-card" style="margin: 0;">
                  <div style="display:flex;justify-content:space-between;align-items:center;">
                    <div>
                      <div class="history-seq">{h['sequence']}</div>
                      <div style="margin-top:5px;font-size:12px;color:#94a3b8;">
                        MW {h['mw']} Da &nbsp;·&nbsp; pI {h['pi']} &nbsp;·&nbsp;
                        GRAVY {h['gravy']} &nbsp;·&nbsp;
                        Novelty {h['novelty']}%
                      </div>
                      <div style="margin-top:3px;font-size:11px;color:#475569;">
                        Closest: {h['top_homology']} &nbsp;·&nbsp; {h['timestamp']}
                      </div>
                    </div>
                    <div style="font-size:22px;font-weight:700;color:{score_color};
                                font-family:'JetBrains Mono',monospace;
                                padding-left:20px;white-space:nowrap;">
                      {h['composite_score']}<span style="font-size:11px;
                      color:#475569;">/100</span>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
                
            with c_btn:
                # Add top margin to align the button vertically with the card
                st.markdown("<div style='margin-top: 18px;'></div>", unsafe_allow_html=True)
                
                # The Load Button
                if st.button("Load 🔬", key=f"load_hist_{i}", use_container_width=True):
                    
                    # 1. Re-analyze the sequence to get the full data dictionary back
                    full_analysis = analyze_peptide(h['sequence'])
                    
                    if full_analysis:
                        # 2. Inject it into the session state
                        st.session_state.generated_candidate = full_analysis
                        st.session_state.iupac_data = generate_iupac_name(full_analysis["sequence"])
                        st.session_state.skeletal_svg = generate_skeletal_svg(full_analysis["sequence"])
                        st.session_state.ai_report = None # Clear the old report so a new one can be made
                        
                        # 3. Refresh the app so it instantly updates Tab 1, 2, and 3
                        st.rerun()

            # A thin divider between rows
            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        st.markdown("---")
        if st.button("🗑 Clear history", use_container_width=False):
            try:
                os.remove(HISTORY_FILE)
                st.rerun()
            except Exception:
                st.error("Could not clear history file.")

        # Download full history as CSV
        csv_lines = ["sequence,length,mw,pi,gravy,instability,novelty,score,timestamp"]
        for h in history:
            csv_lines.append(
                f"{h['sequence']},{h['length']},{h['mw']},{h['pi']},"
                f"{h['gravy']},{h['instability']},{h['novelty']},"
                f"{h['composite_score']},{h['timestamp']}"
            )
        st.download_button(
            label="📥 Download history as CSV",
            data="\n".join(csv_lines),
            file_name="peptide_history.csv",
            mime="text/csv",
            use_container_width=True
        )