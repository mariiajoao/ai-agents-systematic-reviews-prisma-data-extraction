#!/usr/bin/env python3
"""
Gera o gráfico de qualidade versus tempo do capítulo 5 em PNG.

Executar na raiz da tese:
    python3 figs/gerar_qualidade_tempo.py

Dependência: matplotlib.
Os dados são lidos da cópia de valores figs/ch5_plot_data.json.
Não são feitas chamadas aos modelos nem alterações às classificações.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
MODEL_STYLES = {
    "qwen3:30b": ("Qwen3", "#4C957D"),
    "mistral-small3.2:24b": ("Mistral Small", "#517EAD"),
    "gpt-oss:20b": ("GPT-OSS", "#B7779F"),
    "qwen2.5:14b": ("Qwen2.5", "#BD8A43"),
}


def generate(data_path: Path, output_path: Path, dpi: int) -> None:
    """
    Compara os mesmos artigos em cada painel, preservando denominadores.

    Eixo x: mediana do tempo decorrido do workflow por artigo, em horas.
    Eixo y: respostas com nota 1 / todos os alvos esperados × 100.
    Os alvos incluem os campos que terminaram em falha de extração.
    Os tempos excluem ingestão e indexação e incluem recovery/falhas.
    """
    points = json.loads(data_path.read_text(encoding="utf-8"))["model_points"]
    expected_models = {
        5: {"qwen3:30b", "mistral-small3.2:24b", "gpt-oss:20b"},
        2: set(MODEL_STYLES),
    }
    for count, expected in expected_models.items():
        rows = [point for point in points if point["n_articles"] == count]
        if len(rows) != len(expected) or {r["model"] for r in rows} != expected:
            raise ValueError(f"Modelos em falta ou duplicados no painel de {count} artigos.")
        for row in rows:
            if row["targets"] != count * 9:
                raise ValueError(f"Denominador inesperado: {row}")
            if not 0 <= row["full"] <= row["targets"]:
                raise ValueError(f"Contagem de respostas inválida: {row}")
            if not math.isfinite(row["median_hours"]) or row["median_hours"] < 0:
                raise ValueError(f"Tempo inválido: {row}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12.5,
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2), sharey=True)
    for ax, count, title in zip(
        axes, [5, 2], ["(a) Same 5 articles", "(b) Same 2 articles"]
    ):
        for point in points:
            if point["n_articles"] != count:
                continue
            label, colour = MODEL_STYLES[point["model"]]
            x = point["median_hours"]
            y = 100 * point["full"] / point["targets"]
            ax.scatter(x, y, s=70, color=colour, edgecolor="white", zorder=3)
            ax.annotate(
                f"{label}\n{point['full']}/{point['targets']}",
                (x, y), xytext=(-5, 5) if point["model"] == "qwen2.5:14b" else (5, 5),
                ha="right" if point["model"] == "qwen2.5:14b" else "left",
                textcoords="offset points", fontsize=10.5,
            )
        ax.set_title(title)
        ax.set_xlabel("Median workflow time\nper article (hours)")
        ax.set_ylim(0, 105)
        ax.margins(x=0.35)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Full-credit targets (%)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"PNG criado: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dados", type=Path,
        default=ROOT / "figs/ch5_plot_data.json",
    )
    parser.add_argument(
        "--saida", type=Path, default=ROOT / "figs/ch5_ar_quality_time.png",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi deve ser positivo.")
    generate(args.dados, args.saida, args.dpi)


if __name__ == "__main__":
    main()
