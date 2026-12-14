from app.agent.graph import split_sentences, unsupported_numbers


def test_split_sentences_keeps_citations_with_their_sentence() -> None:
    text = "CH4 peaked at 1.88% [SQL]. The limit is 1.25% [Coal Mines Regulations, 2017 (DGMS), p. 86].\n- item two"
    assert split_sentences(text) == [
        "CH4 peaked at 1.88% [SQL].",
        "The limit is 1.25% [Coal Mines Regulations, 2017 (DGMS), p. 86].",
        "- item two",
    ]


def test_numbers_must_appear_in_evidence_allowing_rounding() -> None:
    pool = [16.2, 19.0, 8.2, 9.9234, 22.0, 43.0]
    assert unsupported_numbers("Lowest O2 was 16.2%, below 19%.", pool) == []
    assert unsupported_numbers("It crosses in about 8 minutes, at 22:43.", pool) == []
    assert unsupported_numbers("Average CO was 9.92 ppm.", pool) == []
    assert unsupported_numbers("Average CO was 9.95 ppm.", pool) == ["9.95"]
    assert unsupported_numbers("The fine is 7000 rupees.", pool) == ["7000"]


def test_numbers_inside_citations_are_ignored() -> None:
    assert unsupported_numbers("Limit is 19% [Coal Mines Regulations, 2017 (DGMS), p. 86].", [19.0]) == []


def test_chemical_formula_digits_are_not_numbers() -> None:
    assert unsupported_numbers("CH4, CO2, H2S and PM2.5 sensors were faulty.", []) == []


def test_trailing_citation_stays_with_its_sentence() -> None:
    assert split_sentences("Lowest O2 was 16.2%. [SQL] Next one.") == ["Lowest O2 was 16.2%. [SQL] Next one."]
    assert split_sentences("Lowest O2 was 16.2% [SQL]. Next one.") == ["Lowest O2 was 16.2% [SQL].", "Next one."]
