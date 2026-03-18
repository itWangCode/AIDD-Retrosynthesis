"""
data/loader.py
==============
Handles single and batch PDB/SMILES retrieval from public databases.
Supports: user input PDB codes, SMILES strings, CSV/TXT batch files.
"""

import os
import requests
import pandas as pd
import time
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


# ─────────────────────────────────────────
#  PDB Download
# ─────────────────────────────────────────

def download_pdb(pdb_id: str, save_dir: str = "data/pdb_files") -> str:
    """Download a single PDB file from RCSB."""
    os.makedirs(save_dir, exist_ok=True)
    pdb_id = pdb_id.upper().strip()
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    out_path = os.path.join(save_dir, f"{pdb_id}.pdb")

    if os.path.exists(out_path):
        print(f"[CACHE] {pdb_id}.pdb already exists.")
        return out_path

    response = requests.get(url, timeout=30)
    if response.status_code == 200:
        with open(out_path, "w") as f:
            f.write(response.text)
        print(f"[OK] Downloaded {pdb_id}.pdb -> {out_path}")
        return out_path
    else:
        raise ValueError(f"[ERROR] PDB {pdb_id} not found (HTTP {response.status_code})")


def batch_download_pdb(pdb_ids: list, save_dir: str = "data/pdb_files",
                        delay: float = 0.5) -> dict:
    """Batch download multiple PDB files."""
    results = {}
    print(f"\n{'='*50}")
    print(f"Batch downloading {len(pdb_ids)} PDB files...")
    print(f"{'='*50}")
    for i, pdb_id in enumerate(pdb_ids, 1):
        print(f"[{i}/{len(pdb_ids)}] Processing {pdb_id}...")
        try:
            path = download_pdb(pdb_id, save_dir)
            results[pdb_id] = {"status": "success", "path": path}
        except Exception as e:
            results[pdb_id] = {"status": "error", "error": str(e)}
        time.sleep(delay)
    return results


# ─────────────────────────────────────────
#  SMILES Validation & Fetching
# ─────────────────────────────────────────

def validate_smiles(smiles: str) -> dict:
    """Validate SMILES and compute basic descriptors."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": False, "smiles": smiles, "error": "Invalid SMILES"}
    
    canonical = Chem.MolToSmiles(mol)
    info = {
        "valid": True,
        "smiles": smiles,
        "canonical_smiles": canonical,
        "molecular_weight": round(Descriptors.MolWt(mol), 3),
        "num_atoms": mol.GetNumAtoms(),
        "num_bonds": mol.GetNumBonds(),
        "num_rings": rdMolDescriptors.CalcNumRings(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "logp": round(Descriptors.MolLogP(mol), 3),
        "tpsa": round(Descriptors.TPSA(mol), 3),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "lipinski_pass": (
            Descriptors.MolWt(mol) <= 500 and
            Descriptors.MolLogP(mol) <= 5 and
            rdMolDescriptors.CalcNumHBD(mol) <= 5 and
            rdMolDescriptors.CalcNumHBA(mol) <= 10
        )
    }
    return info


def fetch_smiles_from_pubchem(compound_name: str) -> str:
    """Fetch canonical SMILES from PubChem by compound name."""
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{compound_name}/property/CanonicalSMILES/JSON"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            smiles = r.json()["PropertyTable"]["Properties"][0]["CanonicalSMILES"]
            print(f"[PubChem] {compound_name} -> {smiles}")
            return smiles
    except Exception as e:
        print(f"[WARN] PubChem lookup failed: {e}")
    return None


def extract_ligand_smiles_from_pdb(pdb_path: str) -> list:
    """Extract HETATM records (ligands) from a PDB file."""
    hetatm_residues = {}
    with open(pdb_path, "r") as f:
        for line in f:
            if line.startswith("HETATM"):
                res_name = line[17:20].strip()
                if res_name not in ("HOH", "WAT", "NA", "CL", "MG", "ZN", "CA", "K"):
                    chain = line[21]
                    res_seq = line[22:26].strip()
                    key = f"{res_name}_{chain}_{res_seq}"
                    hetatm_residues[key] = res_name
    return list(set(hetatm_residues.values()))


# ─────────────────────────────────────────
#  Batch File Loaders
# ─────────────────────────────────────────

def load_batch_csv(filepath: str) -> pd.DataFrame:
    """
    Load batch input CSV. Expected columns (flexible):
      - 'smiles'   : SMILES string
      - 'pdb_id'   : PDB code (optional)
      - 'name'     : Molecule name (optional)
      - 'docking_score': Docking score (optional)
    """
    df = pd.read_csv(filepath)
    df.columns = [c.lower().strip() for c in df.columns]
    
    required = set(df.columns) & {"smiles", "pdb_id"}
    if not required:
        raise ValueError("CSV must have at least 'smiles' or 'pdb_id' column.")
    
    print(f"[BATCH] Loaded {len(df)} entries from {filepath}")
    print(f"  Columns: {list(df.columns)}")
    
    # Validate SMILES if present
    if "smiles" in df.columns:
        valid_count = sum(1 for s in df["smiles"].dropna()
                         if Chem.MolFromSmiles(str(s)) is not None)
        print(f"  Valid SMILES: {valid_count}/{len(df)}")
    
    return df


def load_batch_txt(filepath: str, mode: str = "smiles") -> list:
    """Load batch TXT file (one SMILES or PDB per line)."""
    with open(filepath, "r") as f:
        items = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    print(f"[BATCH] Loaded {len(items)} {mode} entries from {filepath}")
    return items


def create_example_batch_csv(save_path: str = "data/example_batch.csv"):
    """Create an example batch CSV for testing."""
    data = {
        "name": ["Aspirin", "Ibuprofen", "Paracetamol", "Caffeine", "Penicillin G"],
        "smiles": [
            "CC(=O)Oc1ccccc1C(=O)O",
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
            "CC(=O)Nc1ccc(O)cc1",
            "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
            "CC1(C(N2C(S1)C(C2=O)NC(=O)Cc3ccccc3)C(=O)O)C"
        ],
        "pdb_id": ["", "", "", "", ""],
        "docking_score": [-7.2, -8.1, -6.5, -5.9, -9.3],
        "source": ["known_drug"] * 5
    }
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"[OK] Example batch CSV saved: {save_path}")
    return save_path


if __name__ == "__main__":
    # Demo
    print("=== Single SMILES Validation ===")
    result = validate_smiles("CC(=O)Oc1ccccc1C(=O)O")
    for k, v in result.items():
        print(f"  {k}: {v}")

    print("\n=== Batch Download PDB ===")
    pdb_results = batch_download_pdb(["1ABC", "2HHB"], save_dir="/tmp/pdb_test")
    print(pdb_results)
