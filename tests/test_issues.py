import polars as pl
import pytest

from issues import OTHER, add_issue_label, load_issue_config


@pytest.fixture
def config(tmp_path):
    mapping = tmp_path / "issue_mapping.csv"
    mapping.write_text(
        "product,issue_raw,issue,note\n"
        "debt_collection,Attempts to collect debt not owed,Attempts to collect debt not owed,actuel\n"
        "debt_collection,Cont'd attempts collect debt not owed,Attempts to collect debt not owed,renommage\n"
        "debt_collection,Electronic communications,Electronic communications,actuel\n"
        "credit_card,Late fee,Fees or interest,ancien\n"
        'credit_card,"Other features, terms, or problems","Other features, terms, or problems",actuel\n',
        encoding="utf-8",
    )
    classes = tmp_path / "issue_classes.csv"
    classes.write_text(
        "product,issue\n"
        "debt_collection,Attempts to collect debt not owed\n"
        "credit_card,Fees or interest\n"
        'credit_card,"Other features, terms, or problems"\n',
        encoding="utf-8",
    )
    return load_issue_config(mapping, classes)


def frame(rows):
    return pl.DataFrame(rows, schema=["product", "issue"], orient="row")


def test_renommage_vers_nom_actuel(config):
    out = add_issue_label(frame([("debt_collection", "Cont'd attempts collect debt not owed")]), *config)
    assert out["issue_h"][0] == "Attempts to collect debt not owed"


def test_ancienne_sous_categorie_regroupee(config):
    out = add_issue_label(frame([("credit_card", "Late fee")]), *config)
    assert out["issue_final"][0] == "Fees or interest"


def test_classe_rare_devient_other(config):
    out = add_issue_label(frame([("debt_collection", "Electronic communications")]), *config)
    assert out["issue_h"][0] == "Electronic communications"
    assert out["issue_final"][0] == OTHER


def test_format_du_label(config):
    out = add_issue_label(frame([("credit_card", "Late fee")]), *config)
    assert out["issue_label"][0] == "credit_card | Fees or interest"


def test_libelle_avec_virgules(config):
    out = add_issue_label(frame([("credit_card", "Other features, terms, or problems")]), *config)
    assert out["issue_label"][0] == "credit_card | Other features, terms, or problems"


def test_meme_motif_produit_different_non_mappe(config):
    with pytest.raises(ValueError):
        add_issue_label(frame([("mortgage", "Late fee")]), *config)


def test_couple_inconnu_erreur_en_mode_strict(config):
    with pytest.raises(ValueError):
        add_issue_label(frame([("credit_card", "Motif inventé")]), *config)


def test_couple_inconnu_other_en_mode_souple(config):
    out = add_issue_label(frame([("credit_card", "Motif inventé")]), *config, strict=False)
    assert out["issue_label"][0] == "credit_card | Other"


def test_nombre_de_lignes_conserve(config):
    df = frame([("credit_card", "Late fee")] * 3 + [("debt_collection", "Electronic communications")] * 2)
    assert add_issue_label(df, *config).height == 5


def test_doublon_dans_le_mapping_refuse(tmp_path):
    mapping = tmp_path / "m.csv"
    mapping.write_text("product,issue_raw,issue,note\na,x,y,n\na,x,z,n\n", encoding="utf-8")
    classes = tmp_path / "c.csv"
    classes.write_text("product,issue\na,y\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_issue_config(mapping, classes)