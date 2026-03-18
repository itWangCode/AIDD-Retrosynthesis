"""
core/retrosynthesis_engine.py
==============================
Template-based retrosynthesis using RDKit SMARTS reaction templates.
This is the BASELINE approach (from open-source literature).

Improved from: https://github.com/rdkit/rdkit (template matching)
and: https://github.com/connorcoley/retrosim (Coley et al., 2017)
"""

from rdkit import Chem
from rdkit.Chem import AllChem, rdChemReactions
from rdkit.Chem import Draw, rdMolDescriptors, Descriptors
import numpy as np
import json
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ─────────────────────────────────────────
#  Reaction Templates (curated library)
# ─────────────────────────────────────────

REACTION_TEMPLATES = {
    # ─── Ester Hydrolysis ───
    "ester_hydrolysis": {
        "smarts": "[C:1](=[O:2])[O:3][c,C:4]>>[C:1](=[O:2])O.[c,C:4]O",
        "name": "Ester Hydrolysis → Carboxylic Acid + Alcohol",
        "category": "Hydrolysis",
        "confidence": 0.90,
        "conditions": "H2O, H+ or OH-, heat",
        "references": "March's Advanced Organic Chemistry 8th Ed."
    },
    # ─── Amide Bond ───
    "amide_hydrolysis": {
        "smarts": "[C:1](=[O:2])[NH:3][c,C:4]>>[C:1](=[O:2])O.[N:3][c,C:4]",
        "name": "Amide Hydrolysis",
        "category": "Hydrolysis",
        "confidence": 0.85,
        "conditions": "H2O, H+/OH-, high temperature",
        "references": "Clayden Organic Chemistry"
    },
    # ─── Suzuki Coupling ───
    "suzuki_biaryl": {
        "smarts": "[c:1]-[c:2]>>[c:1]Br.[c:2]B(O)O",
        "name": "Retro-Suzuki Coupling (biaryl disconnection)",
        "category": "C-C Coupling",
        "confidence": 0.85,
        "conditions": "Pd(PPh3)4, K2CO3, EtOH/H2O, 80°C",
        "references": "Suzuki, Nobel Prize 2010"
    },
    # ─── N-Acylation ───
    "n_acylation": {
        "smarts": "[NH:1][C:2](=[O:3])[c,C:4]>>[NH2:1].[c,C:4][C:2](=[O:3])Cl",
        "name": "N-Acylation (Amide from amine + acid chloride)",
        "category": "Acylation",
        "confidence": 0.88,
        "conditions": "Et3N, DCM, 0°C→RT",
        "references": "Standard amide coupling protocol"
    },
    # ─── Alkyl halide substitution ───
    "alkyl_substitution": {
        "smarts": "[c,C:1][O:2][CH2:3]>>[c,C:1]O.[Br][CH2:3]",
        "name": "O-Alkylation (ether from phenol + alkyl halide)",
        "category": "Etherification",
        "confidence": 0.80,
        "conditions": "K2CO3, DMF, 60°C",
        "references": "Williamson Ether Synthesis"
    },
    # ─── Reductive amination ───
    "reductive_amination": {
        "smarts": "[c,C:1][NH:2][CH2:3][c,C:4]>>[c,C:1][NH2:2].[c,C:4][CH:3]=O",
        "name": "Retro-Reductive Amination",
        "category": "Amination",
        "confidence": 0.78,
        "conditions": "NaBH3CN or NaBH(OAc)3, MeOH",
        "references": "Standard reductive amination protocol"
    },
    # ─── Acetylation ───
    "acetylation": {
        "smarts": "[c,C:1][O:2][C:3](=[O:4])C>>[c,C:1][OH:2]",
        "name": "Retro-Acetylation (Phenol from acetate)",
        "category": "Deprotection",
        "confidence": 0.88,
        "conditions": "Ac2O or AcCl, pyridine",
        "references": "Standard acetylation"
    },
    # ─── Carboxylation ───
    "carboxyl_reduction": {
        "smarts": "[c,C:1][C:2](=[O:3])O>>[c,C:1][CH2:2]O",
        "name": "Carboxylic Acid from Primary Alcohol (oxidation)",
        "category": "Oxidation",
        "confidence": 0.75,
        "conditions": "TEMPO, NaOCl, or Jones oxidation",
        "references": "Oxidation of primary alcohols"
    },
    # ─── Ring opening (lactam) ───
    "lactam_ring": {
        "smarts": "[C:1](=[O:2])[N:3][CH2:4][CH2:5]>>[C:1](=[O:2])O.[N:3][CH2:4][CH2:5]",
        "name": "Retro-Lactam Ring Opening",
        "category": "Ring Opening",
        "confidence": 0.72,
        "conditions": "H2O, acid or base",
        "references": "Lactam hydrolysis"
    },
    # ─── Mitsunobu ester ───
    "mitsunobu_ester": {
        "smarts": "[C:1](=[O:2])[O:3][CH:4]>>[C:1](=[O:2])O.[CH:4]O",
        "name": "Retro-Mitsunobu Esterification",
        "category": "Esterification",
        "confidence": 0.73,
        "conditions": "DIAD, PPh3, THF, 0°C→RT",
        "references": "Mitsunobu 1981, Synthesis 1981, 1"
    },
}


# ─────────────────────────────────────────
#  Data classes
# ─────────────────────────────────────────

@dataclass
class RetroStep:
    """Single retrosynthetic step."""
    depth: int
    smiles: str
    precursors: List[str]
    reaction_name: str
    reaction_smarts: str
    category: str
    confidence: float
    conditions: str
    template_id: str
    score: float = 0.0
    is_purchasable: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "depth": self.depth,
            "smiles": self.smiles,
            "precursors": self.precursors,
            "reaction_name": self.reaction_name,
            "category": self.category,
            "confidence": round(self.confidence, 3),
            "conditions": self.conditions,
            "score": round(self.score, 3),
            "is_purchasable": self.is_purchasable,
        }


@dataclass
class SynthesisRoute:
    """Complete synthesis route with multiple steps."""
    target_smiles: str
    target_name: str
    steps: List[RetroStep] = field(default_factory=list)
    overall_score: float = 0.0
    algorithm: str = "template_based"
    depth: int = 0
    success: bool = False

    def compute_score(self):
        """Compute overall route score (geometric mean of step confidences)."""
        if not self.steps:
            self.overall_score = 0.0
            return
        confidences = [s.confidence for s in self.steps]
        self.overall_score = float(np.prod(confidences) ** (1 / len(confidences)))
        self.depth = len(self.steps)
        self.success = True

    def to_dict(self) -> dict:
        self.compute_score()
        return {
            "target": self.target_smiles,
            "name": self.target_name,
            "algorithm": self.algorithm,
            "overall_score": round(self.overall_score, 3),
            "num_steps": self.depth,
            "steps": [s.to_dict() for s in self.steps],
        }


# ─────────────────────────────────────────
#  PURCHASABLE DATABASE (simplified)
# ─────────────────────────────────────────

PURCHASABLE_SMILES = {
    # Common building blocks from Sigma-Aldrich / Enamine
    "c1ccccc1", "CC(=O)O", "Oc1ccccc1", "NCc1ccccc1",
    "BrCc1ccccc1", "Clc1ccccc1", "c1cc(Cl)ccc1", "OC(=O)c1ccccc1",
    "CC(C)=O", "CCO", "CCOC(=O)CC(=O)OCC", "NCC(=O)O",
    "O=Cc1ccccc1", "CC(=O)Cl", "ClCCl", "c1ccncc1",
    "O=C(O)c1cccc(C(=O)O)c1", "Nc1ccccc1", "c1ccc(N)cc1",
}


def is_purchasable(smiles: str) -> bool:
    """Check if a molecule is in the purchasable database."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    canonical = Chem.MolToSmiles(mol)
    # Simple check: small molecules with <= 8 heavy atoms are "purchasable"
    if mol.GetNumHeavyAtoms() <= 6:
        return True
    return canonical in PURCHASABLE_SMILES


# ─────────────────────────────────────────
#  Baseline Template Engine
# ─────────────────────────────────────────

class TemplateRetrosynthesisEngine:
    """
    BASELINE: Template-based retrosynthesis engine.
    Applies SMARTS reaction templates to disconnect target molecules.
    
    Based on: Coley et al. (2017), retrosim
    GitHub: https://github.com/connorcoley/retrosim
    
    OUR IMPROVEMENT: Added confidence scoring, purchasability checking,
    route ranking, and iterative multi-step analysis.
    """

    def __init__(self, templates: dict = None, max_depth: int = 4):
        self.templates = templates or REACTION_TEMPLATES
        self.max_depth = max_depth
        self._compiled = {}
        self._compile_templates()

    def _compile_templates(self):
        """Pre-compile reaction SMARTS for efficiency."""
        for tid, tdata in self.templates.items():
            try:
                rxn = AllChem.ReactionFromSmarts(tdata["smarts"])
                if rxn is not None:
                    self._compiled[tid] = rxn
            except Exception as e:
                pass  # Skip invalid templates

    def apply_template(self, smiles: str, template_id: str) -> List[List[str]]:
        """Apply a single reaction template to a SMILES."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or template_id not in self._compiled:
            return []

        rxn = self._compiled[template_id]
        try:
            products = rxn.RunReactants((mol,))
        except Exception:
            return []

        results = []
        for product_set in products:
            precursors = []
            valid = True
            for p in product_set:
                try:
                    Chem.SanitizeMol(p)
                    s = Chem.MolToSmiles(p)
                    if s and s != smiles:
                        precursors.append(s)
                    else:
                        valid = False
                except Exception:
                    valid = False
            if valid and precursors:
                results.append(list(set(precursors)))

        return results[:3]  # Return top 3 unique disconnections

    def analyze_single(self, smiles: str, name: str = "Target",
                        depth: int = 0) -> List[RetroStep]:
        """Analyze one molecule - return all applicable retrosteps."""
        steps = []
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return steps

        for tid, tdata in self.templates.items():
            if tid not in self._compiled:
                continue
            precursor_sets = self.apply_template(smiles, tid)
            for prec_set in precursor_sets:
                # Score: base confidence * complexity bonus
                mw = Descriptors.MolWt(mol)
                complexity_bonus = min(0.1, mw / 5000)
                score = tdata["confidence"] + complexity_bonus

                step = RetroStep(
                    depth=depth,
                    smiles=smiles,
                    precursors=prec_set,
                    reaction_name=tdata["name"],
                    reaction_smarts=tdata["smarts"],
                    category=tdata["category"],
                    confidence=tdata["confidence"],
                    conditions=tdata["conditions"],
                    template_id=tid,
                    score=score,
                    is_purchasable=all(is_purchasable(p) for p in prec_set),
                )
                steps.append(step)

        # Sort by score
        steps.sort(key=lambda x: x.score, reverse=True)
        return steps

    def full_retrosynthesis(self, smiles: str, name: str = "Target") -> SynthesisRoute:
        """
        Multi-step retrosynthetic analysis (iterative deepening).
        Returns best route up to max_depth steps.
        """
        route = SynthesisRoute(target_smiles=smiles, target_name=name,
                               algorithm="template_based_improved")

        current_smiles = smiles
        for depth in range(self.max_depth):
            steps = self.analyze_single(current_smiles, name, depth)
            if not steps:
                break

            best_step = steps[0]
            route.steps.append(best_step)

            # Check if all precursors are purchasable
            if best_step.is_purchasable:
                break

            # Continue with most complex precursor
            if best_step.precursors:
                mols = [(p, Chem.MolFromSmiles(p)) for p in best_step.precursors]
                mols = [(s, m) for s, m in mols if m is not None]
                if mols:
                    current_smiles = max(mols, key=lambda x: x[1].GetNumHeavyAtoms())[0]
                else:
                    break

        route.compute_score()
        return route

    def batch_analyze(self, smiles_list: list, names: list = None) -> List[SynthesisRoute]:
        """Batch retrosynthetic analysis."""
        if names is None:
            names = [f"Molecule_{i+1}" for i in range(len(smiles_list))]

        routes = []
        print(f"\n{'='*55}")
        print(f"  Batch Retrosynthesis: {len(smiles_list)} molecules")
        print(f"{'='*55}")

        for i, (smiles, name) in enumerate(zip(smiles_list, names), 1):
            print(f"  [{i}/{len(smiles_list)}] Analyzing {name}...")
            try:
                route = self.full_retrosynthesis(smiles, name)
                routes.append(route)
                print(f"    Steps: {route.depth}, Score: {route.overall_score:.3f}")
            except Exception as e:
                print(f"    [ERROR] {e}")

        print(f"\n  Completed: {sum(1 for r in routes if r.success)}/{len(routes)} success")
        return routes


if __name__ == "__main__":
    engine = TemplateRetrosynthesisEngine(max_depth=4)

    # Test with aspirin
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    route = engine.full_retrosynthesis(smiles, "Aspirin")

    print(f"\nTarget: Aspirin")
    print(f"Algorithm: {route.algorithm}")
    print(f"Steps: {route.depth}")
    print(f"Overall Score: {route.overall_score:.3f}")
    for i, step in enumerate(route.steps, 1):
        print(f"\n  Step {i}: {step.reaction_name}")
        print(f"  Precursors: {step.precursors}")
        print(f"  Conditions: {step.conditions}")
        print(f"  Confidence: {step.confidence:.2f}")
