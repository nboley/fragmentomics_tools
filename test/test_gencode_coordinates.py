"""GENCODE GFF3 loaders must return 0-based half-open coordinates.

GFF3 is 1-based and closed: a feature at columns 4-5 ``1001 2000`` covers the
0-based half-open interval [1000, 2000). Every expected value below is derived
by hand from that rule, for one + gene and one - gene.
"""

import gzip

import pytest

from fragmentomics_tools.public_data_resources import expression
from fragmentomics_tools.public_data_resources.gencode import (
    load_exons_rdf,
    load_gencode_genes_rdf,
    load_tss_rdf,
)

# Two real gene names so HematopoieticGeneExpression can join them to the
# bundled counts table.
PLUS, MINUS = "OR4F5", "FAM138A"


def attrs(gene_id, gene_name, transcript_id):
    return (
        f"ID=x;Parent=y;gene_id={gene_id}.1;transcript_id={transcript_id}.1;"
        f"gene_type=protein_coding;gene_name={gene_name};"
        f"transcript_name={gene_name}-201;level=2;"
        f"tag=basic,Ensembl_canonical,MANE_Select"
    )


PLUS_ATTRS = attrs("ENSG01", PLUS, "ENST01")
MINUS_ATTRS = attrs("ENSG02", MINUS, "ENST02")

# + gene: transcript 1001..2000, 5'UTR 1001..1100, 3'UTR 1901..2000
# - gene: transcript 5001..6000, 5'UTR 5901..6000, 3'UTR 5001..5100
GFF3_ROWS = [
    ("chr1", "transcript", 1001, 2000, "+", PLUS_ATTRS),
    ("chr1", "exon", 1001, 1500, "+", PLUS_ATTRS),
    ("chr1", "five_prime_UTR", 1001, 1100, "+", PLUS_ATTRS),
    ("chr1", "three_prime_UTR", 1901, 2000, "+", PLUS_ATTRS),
    ("chr1", "transcript", 5001, 6000, "-", MINUS_ATTRS),
    ("chr1", "exon", 5501, 6000, "-", MINUS_ATTRS),
    ("chr1", "five_prime_UTR", 5901, 6000, "-", MINUS_ATTRS),
    ("chr1", "three_prime_UTR", 5001, 5100, "-", MINUS_ATTRS),
]


@pytest.fixture
def gff3_path(tmp_path):
    path = tmp_path / "mini.gff3.gz"
    with gzip.open(path, "wt") as fp:
        fp.write("##gff-version 3\n")
        for contig, element, start, stop, strand, meta in GFF3_ROWS:
            fp.write("\t".join(
                [contig, "HAVANA", element, str(start), str(stop), ".",
                 strand, ".", meta]
            ) + "\n")
    return str(path)


def by_name(rdf):
    return {r.gene_name: (r.start, r.stop) for r in rdf.itertuples()}


def tss_tes_by_name(rdf):
    return {r.gene_name: (r.tss, r.tes) for r in rdf.itertuples()}


def test_genes_rdf_is_zero_based(gff3_path):
    got = by_name(load_gencode_genes_rdf(path=gff3_path))
    assert got == {PLUS: (1000, 2000), MINUS: (5000, 6000)}


def test_genes_rdf_tss_tes(gff3_path):
    # + gene: tss = 5'UTR start = 1000, tes = 3'UTR stop = 2000.
    # - gene: tss = 5'UTR stop = 6000, tes = 3'UTR start = 5000.
    got = tss_tes_by_name(load_gencode_genes_rdf(path=gff3_path))
    assert got == {PLUS: (1000, 2000), MINUS: (6000, 5000)}


def test_tss_rdf_is_zero_based(gff3_path):
    got = by_name(load_tss_rdf(gencode_path=gff3_path))
    # 5' bases: + at 0-based 1000, - at 0-based 5999. resize_regions(16)
    # puts each at oriented index 8.
    assert got == {PLUS: (992, 1008), MINUS: (5992, 6008)}


def test_exons_rdf_is_zero_based(gff3_path):
    got = by_name(load_exons_rdf(gencode_path=gff3_path))
    assert got == {PLUS: (1000, 1500), MINUS: (5500, 6000)}


def test_gene_expression_load_uses_gencode_path(gff3_path):
    got = expression.HematopoieticGeneExpression.load(gencode_path=gff3_path)
    assert by_name(got) == {PLUS: (1000, 2000), MINUS: (5000, 6000)}
