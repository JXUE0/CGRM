import torch
from cgrm_model import CGRMCompleteModel

def main():
    print("Cargando cerebro CGRM cristalizado ('cgrm_brain_weights.pt')...")
    model = CGRMCompleteModel(dim=128)

    checkpoint = torch.load("cgrm_brain_weights.pt", map_location=torch.device("cpu"))
    model.load_brain(checkpoint)

    print(f"¡Cerebro listo en R^{model.dim}! Conceptos: {len(model.vault):,} | Rotores activos: {len(model.rotors)}")
    print("=" * 72)
    print("  MODO INTERACTIVO CGRM ACTIVADO")
    print("  • Consulta conceptos (ej: 'que es el agua?', 'fuego y hielo', 'perro')")
    print("  • Enseña leyes causales (ej: 'aprender: fuego + agua = vapor')")
    print("  • Calcula con rotores (ej: '3439 + 483') o escribe 'salir'")
    print("=" * 72 + "\n")

    while True:
        try:
            user_input = input("Tú > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCerrando sesión CGRM.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("salir", "exit", "quit"):
            model.save_brain()
            print("¡Hasta luego!")
            break

        if "=>" in user_input:
            prem, conc = [p.strip() for p in user_input.split("=>", 1)]
            print(f"CGRM > {model.learn_chain_rule(prem, conc)}\n")
            continue

        if user_input.lower().startswith("deducir:"):
            q_ded = user_input.split(":", 1)[1].strip()
            print(f"CGRM > {model.deduce_chain(q_ded)}\n")
            continue

        if user_input.lower().startswith("aprender:"):
            partes = user_input[9:].split("=")
            if len(partes) == 2 and "+" in partes[0]:
                a, b = [t.strip() for t in partes[0].split("+", 1)]
                efecto = partes[1].strip()
                print(f"CGRM > {model.learn_fact(a, b, efecto)}\n")
                continue

        print(f"CGRM > {model.respond(user_input)}\n")

if __name__ == "__main__":
    main()