"""Gene TSS/TES come from the representative transcript.

The representative is the ``MANE_Select`` transcript, else the
``Ensembl_canonical`` one; genes with neither are dropped. Each MANE gene
also has a longer untagged transcript and a split 5' UTR, so taking the most
common UTR coordinate (ties to the smallest) gives a different answer.

Expected values are derived by hand from the GFF3 rows: a 1-based closed
feature ``a b`` is the 0-based half-open interval [a-1, b). ``tss``/``tes``
are region boundaries, so on + ``tss = start`` and ``tes = stop``, on -
``tss = stop`` and ``tes = start``.
"""

import gzip

import pytest

from fragmentomics_tools.public_data_resources.gencode import (
    load_gencode_genes_rdf,
    load_tss_rdf,
)

MANE_TAGS = "tag=basic,Ensembl_canonical,MANE_Select"
CANON_TAGS = "tag=basic,Ensembl_canonical"
NO_TAGS = "tag=basic"


def attrs(gene, transcript, tags):
    return (
        f"ID={transcript}.1;Parent=ENSG{gene}.1;gene_id=ENSG{gene}.1;"
        f"transcript_id=ENST{transcript}.1;gene_type=protein_coding;"
        f"gene_name=G{gene};transcript_name=G{gene}-{transcript};level=2;{tags}"
    )


def rows(gene, transcript, tags, strand, span, five, three):
    meta = attrs(gene, transcript, tags)
    out = [("transcript", *span, strand, meta)]
    out += [("five_prime_UTR", a, b, strand, meta) for a, b in five]
    out += [("three_prime_UTR", a, b, strand, meta) for a, b in three]
    return out


GFF3_ROWS = (
    # + gene, MANE transcript 1001..3000 with a split 5' UTR.
    rows("01", "011", MANE_TAGS, "+", (1001, 3000),
         [(1001, 1050), (1201, 1250)], [(2901, 3000)])
    # Longer untagged transcript 501..3500 with an internal 3' UTR piece.
    + rows("01", "012", NO_TAGS, "+", (501, 3500),
           [(501, 600)], [(2401, 2450), (3401, 3500)])
    # - gene, MANE transcript 10001..12000 with a split 5' UTR.
    + rows("02", "021", MANE_TAGS, "-", (10001, 12000),
           [(11951, 12000), (11701, 11750)], [(10001, 10100)])
    + rows("02", "022", NO_TAGS, "-", (9501, 12500),
           [(12401, 12500)], [(9501, 9600), (10501, 10550)])
    # + gene with no MANE transcript; the canonical one is 20001..21000.
    + rows("03", "031", CANON_TAGS, "+", (20001, 21000),
           [(20001, 20100)], [(20901, 21000)])
    + rows("03", "032", NO_TAGS, "+", (19001, 21500),
           [(19001, 19100)], [(21401, 21500)])
    # + gene with neither tag: dropped.
    + rows("04", "041", NO_TAGS, "+", (30001, 31000),
           [(30001, 30100)], [(30901, 31000)])
)


@pytest.fixture
def gff3_path(tmp_path):
    path = tmp_path / "multi.gff3.gz"
    with gzip.open(path, "wt") as fp:
        fp.write("##gff-version 3\n")
        for element, start, stop, strand, meta in GFF3_ROWS:
            fp.write("\t".join(
                ["chr1", "HAVANA", element, str(start), str(stop), ".",
                 strand, ".", meta]
            ) + "\n")
    return str(path)


def test_genes_use_representative_transcript(gff3_path):
    genes = load_gencode_genes_rdf(path=gff3_path)
    got = {
        r.gene_name: (r.tss, r.tes, r.start, r.stop)
        for r in genes.itertuples()
    }
    assert got == {
        # MANE 1001..3000 -> [1000, 3000).
        "G01": (1000, 3000, 1000, 3000),
        # MANE 10001..12000 on - -> [10000, 12000); 5' boundary is 12000.
        "G02": (12000, 10000, 10000, 12000),
        # canonical 20001..21000 -> [20000, 21000).
        "G03": (20000, 21000, 20000, 21000),
    }


def test_genes_keep_gene_columns(gff3_path):
    genes = load_gencode_genes_rdf(path=gff3_path)
    assert sorted(genes.df.index) == ["ENSG01", "ENSG02", "ENSG03"]
    assert dict(zip(genes.gene_name, genes.strand)) == {
        "G01": "+", "G02": "-", "G03": "+",
    }


def test_tss_rdf_marks_representative_window(gff3_path):
    tss = load_tss_rdf(gencode_path=gff3_path)
    got = {(r.transcript_id, r.start, r.stop, r.representative)
           for r in tss.itertuples()}
    # 5' base: + at start-1, - at stop-1; resize_regions(16) puts it at
    # oriented index 8, so + spans [b-8, b+8) and - spans [b-7, b+9).
    assert got == {
        ("ENST011", 992, 1008, True),
        ("ENST012", 492, 508, False),
        ("ENST021", 11992, 12008, True),
        ("ENST022", 12492, 12508, False),
        ("ENST031", 19992, 20008, True),
        ("ENST032", 18992, 19008, False),
        ("ENST041", 29992, 30008, False),
    }
