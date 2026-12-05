import pandas as pd

from fragmentomics_tools.dataframe import RegionDataFrame

DEFAULT_GENCODE_V49_GFF3 = "/efs/analytics/nathanboley/data_resources/gencode/gencode.v49.basic.annotation.gff3.gz"


def read_gff3(path):
    """Read a GENCODE GFF3 into 0-based half-open coordinates.

    GFF3 is 1-based and closed, so a feature at ``1001 2000`` becomes
    ``start=1000, stop=2000``. Every loader here reads through this function
    so that no GFF3 coordinate reaches a RegionDataFrame unconverted.

    Returns a DataFrame with columns contig, element, start, stop, strand
    and meta (the raw attribute string).
    """
    df = pd.read_table(
        path,
        usecols=[0, 2, 3, 4, 6, 8],
        names=["contig", "element", "start", "stop", "strand", "meta"],
        comment="#",
    )
    df["start"] -= 1
    return df


def representative_transcript_ids(transcripts):
    """Pick one representative transcript per gene.

    The representative is the transcript tagged ``MANE_Select``, or the one
    tagged ``Ensembl_canonical`` when the gene has no MANE transcript. Genes
    with neither tag get no representative. GENCODE tags at most one
    transcript per gene with each, so the choice is unique; a gene with two
    would raise rather than be resolved arbitrarily.

    Args:
        transcripts: ``read_gff3`` rows with ``element == 'transcript'`` and a
            ``gene_id`` column; ``meta`` must still be present.

    Returns:
        A Series mapping gene_id to the representative row's index label.
    """
    tags = transcripts.meta.str.extract(r"(?:^|;)tag=([^;]*)", expand=False).fillna("")
    tag_sets = tags.str.split(",")
    picked = {}
    for tag in ["MANE_Select", "Ensembl_canonical"]:
        has_tag = transcripts[tag_sets.apply(lambda s: tag in s)]
        dup = has_tag.gene_id[has_tag.gene_id.duplicated()]
        if len(dup):
            raise ValueError(f"more than one {tag} transcript for gene(s) {sorted(set(dup))[:5]}")
        for gene_id, idx in zip(has_tag.gene_id, has_tag.index):
            picked.setdefault(gene_id, idx)
    return pd.Series(picked, dtype=object)


def load_gencode_genes_rdf(ref="hg38", path=None):
    """One region per gene, spanning its representative transcript.

    The representative transcript is the gene's ``MANE_Select`` transcript,
    else its ``Ensembl_canonical`` one (see ``representative_transcript_ids``).
    The gene set is the genes with at least one 5' UTR and one 3' UTR row,
    off chrM and chrY. Genes in that set with neither tag are DROPPED: there
    is no annotated main transcript to take an end from, and an outermost
    span would just substitute a different arbitrary choice (5 genes in
    GENCODE v49 basic).

    Coordinates are 0-based half-open. ``tss`` and ``tes`` are the region
    boundaries at the gene's 5' and 3' ends: on + ``tss == start`` and
    ``tes == stop``; on - ``tss == stop`` and ``tes == start``. Use
    ``five_prime_ends()`` / ``three_prime_ends()`` for the end bases.

    Args:
        ref: must be "hg38".
        path: a GENCODE GFF3. Defaults to ``DEFAULT_GENCODE_V49_GFF3``.
    """
    assert ref == "hg38"
    if path is None:
        path = DEFAULT_GENCODE_V49_GFF3

    df = read_gff3(path).query(
        "contig not in ['chrM', 'chrY'] and "
        "element in ['transcript', 'three_prime_UTR', 'five_prime_UTR']"
    )
    df["gene_id"] = df.meta.str.extract(r";gene_id=(ENSG?\d+)\.\d+;", expand=False)
    df["gene_name"] = df.meta.str.extract(r";gene_name=(.+?);", expand=False)

    utrs = df[df.element != "transcript"]
    n_utr_kinds = utrs.groupby("gene_id").element.nunique()
    genes_with_utrs = n_utr_kinds.index[n_utr_kinds == 2]

    transcripts = df[df.element == "transcript"]
    rep = transcripts.loc[representative_transcript_ids(transcripts).values]
    rep = rep[rep.gene_id.isin(genes_with_utrs)]

    plus = rep.strand == "+"
    rdf = rep[["gene_id", "gene_name", "contig", "strand"]].set_index("gene_id")
    rdf["tss"] = rep.start.where(plus, rep.stop).values
    rdf["tes"] = rep.stop.where(plus, rep.start).values
    rdf["start"] = rdf[["tss", "tes"]].min(axis=1)
    rdf["stop"] = rdf[["tss", "tes"]].max(axis=1)

    return RegionDataFrame(rdf.sort_values(["contig", "start"]), ref=ref)


def load_tss_rdf(gencode_path=None):
    """Load transcription start sites from a GENCODE GFF3 annotation file.

    Parses transcript records, extracts the TSS (strand-aware), resizes to 16bp
    windows, and groups by unique genomic position, aggregating transcript IDs
    and names. Every transcript contributes a window; ``representative`` is
    True on the window holding the gene's representative transcript, the
    same transcript ``load_gencode_genes_rdf`` takes its ``tss`` from, so
    filtering on it gives one TSS window per gene consistent with that loader.

    Args:
        gencode_path: Path to a GENCODE GFF3 file. Defaults to
            DEFAULT_GENCODE_V49_GFF3.

    Returns:
        A RegionDataFrame with columns: contig, start, stop, strand, gene_id,
        gene_name, gene_type, element, transcript_id (comma-separated),
        transcript_name (comma-separated), n_transcripts, representative.
    """
    if gencode_path is None:
        gencode_path = DEFAULT_GENCODE_V49_GFF3
    rdf = read_gff3(gencode_path).query("element == 'transcript'")
    rdf["transcript_id"] = rdf.meta.str.extract(r";transcript_id=(ENST?\d+)\.\d+;")
    rdf["transcript_name"] = rdf.meta.str.extract(r";transcript_name=(.+?);")
    rdf["gene_id"] = rdf.meta.str.extract(r";gene_id=(ENSG?\d+)\.\d+;")
    rdf["gene_name"] = rdf.meta.str.extract(r";gene_name=(.+?);")
    rdf["gene_type"] = rdf.meta.str.extract(r";gene_type=(.+?);")
    rdf["representative"] = rdf.index.isin(representative_transcript_ids(rdf).values)
    rdf = rdf.drop(columns=["meta"])
    rdf = rdf.drop_duplicates()
    rdf = RegionDataFrame(rdf, ref='hg38').reset_index(drop=True)
    rdf = rdf.truncate_regions(right_amt=rdf.region_lengths-1, strand_aware=True).resize_regions(16).reset_index(drop=True)
    per_window = {'transcript_id', 'transcript_name', 'representative'}
    rdf = RegionDataFrame(rdf.df.groupby(list(set(rdf.columns) - per_window)).apply(
        lambda x: pd.Series(dict(
            transcript_id=",".join(x.transcript_id),
            transcript_name=",".join(x.transcript_name),
            n_transcripts=x.shape[0],
            representative=bool(x.representative.any()),
        ))
        , include_groups=False
    ).reset_index(), ref='hg38')
    return rdf.reorder_columns()


def load_exons_rdf(gencode_path=None):
    """Load protein-coding exon regions from a GENCODE GFF3 annotation file.

    Parses exon records and filters to protein_coding gene_type only.

    Args:
        gencode_path: Path to a GENCODE GFF3 file. Defaults to
            DEFAULT_GENCODE_V49_GFF3.

    Returns:
        A RegionDataFrame with columns: contig, start, stop, strand, element,
        gene_id, gene_name, gene_type.
    """
    if gencode_path is None:
        gencode_path = DEFAULT_GENCODE_V49_GFF3
    rdf = read_gff3(gencode_path).query("element == 'exon'")
    rdf["gene_id"] = rdf.meta.str.extract(r";gene_id=(ENSG?\d+)\.\d+;")
    rdf["gene_name"] = rdf.meta.str.extract(r";gene_name=(.+?);")
    rdf["gene_type"] = rdf.meta.str.extract(r";gene_type=(.+?);")
    rdf = rdf.drop(columns=["meta"])
    rdf = rdf.query("gene_type == 'protein_coding'")
    rdf = rdf.drop_duplicates()
    rdf = RegionDataFrame(rdf, ref='hg38').reset_index(drop=True)
    return rdf
