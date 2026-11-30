import pytest

from prospectiq.ingest import ingest_pdf, load_processed
from prospectiq.ingest.chunk import CARD_TOKEN_LIMIT, count_tokens
from prospectiq.ingest.sections import assign_sections, match_heading

CANONICAL = {
    "SUMMARY OF THE OFFER DOCUMENT": "Summary of the Offer Document",
    "RISK FACTORS": "Risk Factors",
    "INDUSTRY OVERVIEW": "Industry Overview",
    "OUR BUSINESS": "Our Business",
    "OUR MANAGEMENT": "Our Management",
    "OUR PROMOTERS": "Our Promoters",
    "CAPITAL STRUCTURE": "Capital Structure",
    "OBJECTS OF THE OFFER": "Objects of the Offer",
    "RESTATED FINANCIAL INFORMATION": "Restated Financial Information",
    "OTHER FINANCIAL INFORMATION": "Other Financial Information",
    "MANAGEMENT'S DISCUSSION AND ANALYSIS": "MD&A",
    "OUTSTANDING LITIGATION AND MATERIAL DEVELOPMENTS": "Outstanding Litigation",
}


@pytest.mark.parametrize(
    ("line", "section"),
    [
        ("SECTION II: RISK FACTORS", "Risk Factors"),
        ("OBJECTS OF THE ISSUE", "Objects of the Offer"),
        ("OUR PROMOTER AND PROMOTER GROUP", "Our Promoters"),
        ("MANAGEMENT’S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND", "MD&A"),
        ("Restated Consolidated Financial Information", "Restated Financial Information"),
        ("DIVIDEND POLICY", None),
    ],
)
def test_match_heading(line, section):
    assert match_heading(line) == section


def test_table_of_contents_page_starts_no_section():
    toc = "TABLE OF CONTENTS\nRISK FACTORS\nOUR BUSINESS\nCAPITAL STRUCTURE\n"
    assert assign_sections(["cover", toc, "RISK FACTORS\nbody"]) == [
        "Front Matter",
        "Front Matter",
        "Risk Factors",
    ]


def test_sections_and_page_labels_match_truth(parsed):
    for doc, _, truth in parsed.values():
        for s in truth["sections"]:
            assert doc.section_of(s["start_page"]) == CANONICAL[s["section"]]
        first_body = truth["front_matter_pages"] + 1
        assert doc.pages[0].printed_label == "i"
        assert doc.pages[first_body - 1].printed_label == "1"


def test_tables_carry_unit_and_title(parsed):
    for doc, _, truth in parsed.values():
        titles = [t.title for t in doc.tables]
        kind = truth["basis"].capitalize()
        assert f"Restated {kind} Statement of Profit and Loss" in titles
        assert all(t.unit == truth["unit"] for t in doc.tables)
        n_periods = len(truth["periods"])
        assert all(len(t.header) == n_periods + 1 for t in doc.tables)


def test_every_chunk_has_page_and_section(parsed):  # FR-1
    for doc, chunks, _ in parsed.values():
        n = len(doc.pages)
        for c in chunks:
            assert 1 <= c.page_start <= c.page_end <= n
            assert c.section
            assert doc.section_of(c.page_start) == c.section == doc.section_of(c.page_end)
            assert count_tokens(c.index_text) <= CARD_TOKEN_LIMIT


def test_table_numbers_not_duplicated_in_prose(parsed):
    doc, chunks, _ = parsed["synth-1001"]
    pnl = next(t for t in doc.tables if "Profit and Loss" in t.title)
    revenue_cell = pnl.rows[0][1]
    prose = " ".join(c.text for c in chunks if c.chunk_type == "prose")
    assert revenue_cell not in prose
    table_chunk = next(c for c in chunks if c.chunk_type == "table" and revenue_cell in c.text)
    assert revenue_cell not in table_chunk.index_text  # the card holds labels, not numbers


def test_ingest_caches_to_disk(synth_docs, tmp_path):
    pdf, truth = synth_docs[0]
    doc, chunks = ingest_pdf(pdf, truth["doc_id"], out_dir=tmp_path)
    doc2, chunks2 = load_processed(truth["doc_id"], out_dir=tmp_path)
    assert doc2 == doc
    assert chunks2 == chunks
