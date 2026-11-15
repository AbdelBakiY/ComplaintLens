"""
Cible Issue (L5) : harmonisation des motifs et regroupement des classes rares.

Deux fichiers de configuration :
- configs/issue_mapping.csv : (product, issue_raw) -> issue harmonisé (anciens noms -> noms actuels)
- configs/issue_classes.csv : liste des (product, issue) gardés comme classes ;
  les autres motifs harmonisés deviennent "Other" pour leur produit.

La liste des classes gardées a été fixée sur train + val (>= 25 récits en val 2024
et >= 20 en train), jamais sur le test.
"""
from pathlib import Path

import polars as pl

OTHER = "Other"
SEP = " | "


def load_issue_config(mapping_path: str | Path, classes_path: str | Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Charge le mapping des motifs et la liste des classes gardées."""
    mapping = pl.read_csv(mapping_path).select(
        "product", "issue_raw", pl.col("issue").alias("issue_h")
    )
    classes = pl.read_csv(classes_path).select(
        "product", pl.col("issue").alias("issue_h")
    )
    dup = mapping.group_by("product", "issue_raw").len().filter(pl.col("len") > 1)
    if dup.height:
        raise ValueError(f"Couples (product, issue_raw) en double dans le mapping : {dup.rows()}")
    return mapping, classes


def add_issue_label(
    df: pl.DataFrame,
    mapping: pl.DataFrame,
    classes: pl.DataFrame,
    issue_col: str = "issue",
    strict: bool = True,
) -> pl.DataFrame:
    """
    Ajoute trois colonnes :
    - issue_h     : motif harmonisé (nom actuel)
    - issue_final : issue_h si c'est une classe gardée, sinon "Other"
    - issue_label : "produit | issue_final", la cible de classification

    strict=True : erreur si un couple (product, motif) est absent du mapping.
    strict=False : ces couples deviennent "Other" (utile pour des données futures).
    """
    kept = classes.with_columns(pl.lit(True).alias("_kept"))
    out = (
        df.join(mapping, left_on=["product", issue_col], right_on=["product", "issue_raw"], how="left")
        .join(kept, on=["product", "issue_h"], how="left")
    )
    missing = out.filter(pl.col("issue_h").is_null()).select("product", issue_col).unique()
    if strict and missing.height:
        raise ValueError(f"{missing.height} couple(s) (product, motif) absents du mapping : {missing.rows()[:5]}")
    out = (
        out.with_columns(
            pl.when(pl.col("_kept").fill_null(False))
            .then(pl.col("issue_h"))
            .otherwise(pl.lit(OTHER))
            .alias("issue_final")
        )
        .with_columns((pl.col("product") + SEP + pl.col("issue_final")).alias("issue_label"))
        .drop("_kept")
    )
    return out