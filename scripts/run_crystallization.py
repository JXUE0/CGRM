import torch
from cgrm.model import extract_spanish_conceptnet_tsv, CliffordTableCrystallizer

print("1. Extrayendo ConceptNet (/c/es/) con puente ontológico orgánico...")
triples_es = extract_spanish_conceptnet_tsv("conceptnet-assertions-5.7.0.csv.gz", max_per_relation=12000, min_en_weight=1.0)

print("\n2. Cristalizando vectores y Rotores en Cl(128,0)...")
crystallizer = CliffordTableCrystallizer(dim=128)
checkpoint_data = crystallizer.crystallize(triples_es, steps=300)

torch.save(checkpoint_data, "cgrm_brain_weights.pt")

print(f"\n¡Cerebro CGRM cristalizado con éxito en 'cgrm_brain_weights.pt'!")
print(f"  • Conceptos únicos en R^128 : {len(checkpoint_data['vault']):,}")
print(f"  • Rotores matriciales SO(d) : {len(checkpoint_data['rotors'])} ({list(checkpoint_data['rotors'].keys())})")