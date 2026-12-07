"""`SampleDataFrame.from_tsv`."""

import pandas as pd
import pytest

from fragmentomics_tools.dataframe import SampleDataFrame


def write(tmp_path, df):
    path = tmp_path / "samples.tsv"
    df.to_csv(path, sep="\t", index=False)
    return str(path)


@pytest.fixture
def lupus_style(tmp_path):
    """The column layout of the lupus frag-h5 sample sheet."""
    return write(tmp_path, pd.DataFrame({
        "sample_id": ["a", "b", "c"],
        "seqrun": ["r1", "r1", "r2"],
        "sample_type": ["case", "control", "case"],
        "h5_path": ["/x/a.h5", "/x/b.h5", "/x/c.h5"],
        "s3_uri": ["s3://b/a.h5", "s3://b/b.h5", "s3://b/c.h5"],
        "size_bytes": [1, 2, 3],
    }))


def test_reads_h5_path_as_frag_h5(lupus_style):
    sdf = SampleDataFrame.from_tsv(lupus_style)
    assert isinstance(sdf, SampleDataFrame)
    assert sdf["sample_id"].tolist() == ["a", "b", "c"]
    assert sdf["frag_h5"].tolist() == ["/x/a.h5", "/x/b.h5", "/x/c.h5"]
    assert "h5_path" not in sdf.columns
    assert sdf["sample_type"].tolist() == ["case", "control", "case"]


def test_reads_frag_h5_column(tmp_path):
    path = write(tmp_path, pd.DataFrame({
        "sample_id": ["a"], "frag_h5": ["/x/a.h5"],
    }))
    assert SampleDataFrame.from_tsv(path)["frag_h5"].tolist() == ["/x/a.h5"]


def test_sample_ids_select_in_the_given_order(lupus_style):
    sdf = SampleDataFrame.from_tsv(lupus_style, sample_ids=["c", "a"])
    assert sdf["sample_id"].tolist() == ["c", "a"]
    assert sdf["frag_h5"].tolist() == ["/x/c.h5", "/x/a.h5"]


def test_unknown_sample_id_raises(lupus_style):
    with pytest.raises(KeyError, match="zz"):
        SampleDataFrame.from_tsv(lupus_style, sample_ids=["a", "zz"])


def test_sample_ids_are_read_as_strings(tmp_path):
    path = write(tmp_path, pd.DataFrame({
        "sample_id": ["007"], "frag_h5": ["/x/a.h5"],
    }))
    assert SampleDataFrame.from_tsv(path)["sample_id"].tolist() == ["007"]


@pytest.mark.parametrize("columns", [
    {"sample_id": ["a"]},
    {"frag_h5": ["/x/a.h5"]},
    {"sample_id": ["a"], "frag_h5": ["/x/a.h5"], "h5_path": ["/x/a.h5"]},
])
def test_bad_columns_raise(tmp_path, columns):
    path = write(tmp_path, pd.DataFrame(columns))
    with pytest.raises(ValueError):
        SampleDataFrame.from_tsv(path)


@pytest.mark.parametrize("sample_id_cell", ["NA", "null", ""])
def test_na_sample_id_raises(tmp_path, sample_id_cell):
    path = tmp_path / "samples.tsv"
    path.write_text(f"sample_id\tfrag_h5\n{sample_id_cell}\t/x/a.h5\n")
    with pytest.raises(ValueError, match="sample_id"):
        SampleDataFrame.from_tsv(str(path))


def test_duplicate_sample_id_row_raises(tmp_path):
    path = write(tmp_path, pd.DataFrame({
        "sample_id": ["a", "a"], "frag_h5": ["/x/a.h5", "/x/a2.h5"],
    }))
    with pytest.raises(ValueError, match="a"):
        SampleDataFrame.from_tsv(path)


def test_duplicate_sample_ids_arg_raises(lupus_style):
    with pytest.raises(ValueError, match="a"):
        SampleDataFrame.from_tsv(lupus_style, sample_ids=["a", "a"])


def test_string_sample_ids_rejected(lupus_style):
    with pytest.raises(TypeError):
        SampleDataFrame.from_tsv(lupus_style, sample_ids="a")


def test_column_order_is_the_file_order_with_sample_ids(tmp_path):
    path = write(tmp_path, pd.DataFrame({
        "x": [1, 2], "frag_h5": ["/x/a.h5", "/x/b.h5"], "sample_id": ["a", "b"],
    }))
    full = SampleDataFrame.from_tsv(path)
    sel = SampleDataFrame.from_tsv(path, sample_ids=["b", "a"])
    assert list(full.columns) == ["x", "frag_h5", "sample_id"]
    assert list(sel.columns) == list(full.columns)
