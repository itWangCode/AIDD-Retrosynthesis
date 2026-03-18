# RetroSynth-ML: Advanced Retrosynthesis Planning with Machine Learning

A modular, ML-powered retrosynthetic analysis pipeline integrating molecular docking results,
molecular dynamics data, and deep learning-based synthesis route prediction.

## Project Structure
```
retrosynthesis_project/
├── core/               # Core retrosynthesis engines
├── models/             # ML/DL models (our improved vs baseline)
├── visualization/      # Times New Roman publication-quality figures
├── data/               # Data loaders (PDB, SMILES, batch)
├── utils/              # Utility functions
├── outputs/            # Generated figures and results
└── examples/           # Example scripts
```

## Algorithms Implemented
1. **Template-based** (RDKit SMARTS) - Baseline
2. **Graph Neural Network (GNN)** - Our improved model
3. **Transformer-based** (improved from MIT Coley group) - Our model
4. **Random Forest fingerprint scoring** - Baseline
5. **Monte Carlo Tree Search (MCTS)** retrosynthesis

## Usage
```bash
# Single molecule
python main.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --name aspirin

# Single PDB
python main.py --pdb 1ABC

# Batch from file
python main.py --batch molecules.csv

# Full pipeline with docking results
python main.py --smiles "..." --docking_score -9.5 --compare_models
```
