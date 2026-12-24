"""Analise mecanizada BLT-lite: le blt-seed*.json recolhidos e aplica
os gates pre-registados (FREEZE.md).
Uso: python analisar_blt_cpu.py <dir>"""
import glob, json, sys
from blt_cpu import gate_blt


def main():
    pasta = sys.argv[1] if len(sys.argv) > 1 else "."
    por_seed = {}
    for caminho in sorted(glob.glob(f"{pasta}/**/blt.json", recursive=True)
                          + glob.glob(f"{pasta}/blt-seed*.json")):
        dados = json.loads(open(caminho).read())
        por_seed[dados["seed"]] = {r["condicao"]: r
                                   for r in dados["resultados"]}
    seeds = sorted(por_seed)
    print(f"seeds recolhidas: {seeds} (n={len(seeds)})")
    for braco in ("byte128", "bpe4096", "blt4", "blt4-sem-latente"):
        losses = [por_seed[s][braco]["loss_byte_final"] for s in seeds]
        tempos = [por_seed[s][braco]["tempo_s"] for s in seeds]
        print(f"{braco:18s} loss/byte media {sum(losses)/len(losses):.5f} "
              f"tempo medio {sum(tempos)/len(tempos):.1f}s")

    def razoes_alvo(a, b):
        # censurado conta como razao >1 declarada: usa tempo total do
        # braco censurado sobre tempo-alvo do controlo (limite inferior)
        out = []
        for s in seeds:
            ta = por_seed[s][a]["tempo_ate_alvo_s"]
            tb = por_seed[s][b]["tempo_ate_alvo_s"]
            if tb is None:
                continue
            out.append((ta if ta is not None
                        else por_seed[s][a]["tempo_s"]) / tb)
        return out

    d_byte = [por_seed[s]["blt4"]["loss_byte_final"]
              - por_seed[s]["byte128"]["loss_byte_final"] for s in seeds]
    d_bpe = [por_seed[s]["blt4"]["loss_byte_final"]
             - por_seed[s]["bpe4096"]["loss_byte_final"] for s in seeds]
    vitorias = sum(1 for d in d_byte if d < 0)
    print(f"blt4 vs byte128: vitorias {vitorias}/{len(seeds)}")
    print(f"blt4 vs bpe4096: d medio {sum(d_bpe)/len(d_bpe):+.5f}")
    abl = [por_seed[s]["blt4-sem-latente"]["loss_byte_final"]
           - por_seed[s]["blt4"]["loss_byte_final"] for s in seeds]
    print(f"ablacao sem-latente - blt4: {sum(abl)/len(abl):+.5f} "
          f"({'latente contribui' if sum(abl)/len(abl) > 0.005 else 'ALERTA: latente nao contribui'})")
    print(json.dumps(gate_blt(d_byte, razoes_alvo("blt4", "byte128"),
                              d_bpe, razoes_alvo("blt4", "bpe4096")),
                     indent=2))


if __name__ == "__main__":
    main()
