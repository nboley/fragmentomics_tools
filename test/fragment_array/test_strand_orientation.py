"""Strand handling in merge, deduplication and the TSS coverage-bias score."""
import numpy as np
import pytest

from fragmentomics_tools.analysis.strand_bias import (
    calc_gene_cov_bias,
    calc_tss_cov_bias,
)
from fragmentomics_tools.fragment_array.fragment_array import (
    FragmentArray,
    RegionFragmentArray,
    merge_fragment_arrays,
)
from fragmentomics_tools.region import Region

L = 10_000


def _rfa(start, frags, strand, length=L):
    """frags: list of (start_0, stop_0, fragment_strand) in genomic order."""
    return RegionFragmentArray(
        starts_0=np.array([f[0] for f in frags], dtype=np.int32),
        stops_0=np.array([f[1] for f in frags], dtype=np.int32),
        fragment_strands=np.array([f[2] for f in frags]),
        region=Region("chr1", start, start + length, strand),
        max_frag_len=511,
    )


def _mirror(frags, length=L):
    """The same fragments read off the other strand: coordinates reflected,
    fragment strands swapped."""
    swap = {"+": "-", "-": "+"}
    return [(length - e, length - s, swap[st]) for s, e, st in frags]


# Plus gene, TSS at L // 2 = 5000, offset 2000: only midpoints >= 7000 count.
PLUS_FRAGS = [
    (7500, 7600, "+"),  # downstream, sense
    (8000, 8100, "+"),  # downstream, sense
    (8200, 8300, "-"),  # downstream, antisense
    (1000, 1100, "+"),  # upstream, ignored
    (1500, 1600, "-"),  # upstream, ignored
]
# Hand count: sense 2, antisense 1.
EXPECTED = {"sense_cov": 2.0, "anti_sense_cov": 1.0}

# PLUS_FRAGS plus an opposite-strand duplicate pair downstream (midpoint
# 9050). The strand-blind key keeps the first fragment of the pair in genomic
# order: "+" (sense) on the plus gene, and on the mirror minus gene its first
# fragment is genomic "-", which is also sense once oriented.
# Hand count: sense 2 + 1 = 3, antisense 1.
DUP_FRAGS = PLUS_FRAGS + [(9000, 9100, "+"), (9000, 9100, "-")]
DUP_EXPECTED = {"sense_cov": 3.0, "anti_sense_cov": 1.0}


class TestMergeOrientsSingleRegion:
    def test_single_minus_region_is_oriented(self):
        rfa = _rfa(0, [(100, 200, "+")], "-", length=1000)
        merged = merge_fragment_arrays([rfa], make_data_direction_match_strand=True)
        assert merged.is_flipped is True
        assert merged.starts_0.tolist() == [800]
        assert merged.stops_0.tolist() == [900]
        assert merged.fragment_strands.tolist() == ["-"]

    def test_flag_off_keeps_genomic_order(self):
        rfa = _rfa(0, [(100, 200, "+")], "-", length=1000)
        merged = merge_fragment_arrays([rfa], make_data_direction_match_strand=False)
        assert merged.is_flipped is False
        assert merged.starts_0.tolist() == [100]

    def test_already_oriented_member_is_not_flipped_again(self):
        minus = _rfa(0, [(100, 200, "+")], "-", length=1000)
        oriented = minus.make_data_direction_match_strand()
        other = _rfa(5000, [(100, 200, "+")], "-", length=1000)
        merged = merge_fragment_arrays([oriented, other])
        assert merged.starts_0.tolist() == [800, 800]

    def test_make_data_direction_match_strand_is_idempotent(self):
        minus = _rfa(0, [(100, 200, "+")], "-", length=1000)
        once = minus.make_data_direction_match_strand()
        twice = once.make_data_direction_match_strand()
        assert twice.is_flipped is True
        assert twice.starts_0.tolist() == once.starts_0.tolist() == [800]

    def test_mixed_flip_states_on_one_region_raises_with_flag_off(self):
        region = Region("chr1", 0, 1000, "+")
        unflipped = RegionFragmentArray(
            starts_0=np.array([100], dtype=np.int32),
            stops_0=np.array([200], dtype=np.int32),
            region=region,
            max_frag_len=511,
            is_flipped=False,
        )
        flipped = RegionFragmentArray(
            starts_0=np.array([800], dtype=np.int32),
            stops_0=np.array([900], dtype=np.int32),
            region=region,
            max_frag_len=511,
            is_flipped=True,
        )
        with pytest.raises(ValueError):
            merge_fragment_arrays(
                [unflipped, flipped], make_data_direction_match_strand=False
            )


class TestDropDuplicateFragmentsStrand:
    def _fa(self, strands):
        return FragmentArray(
            np.array([10, 10], dtype=np.int32),
            np.array([60, 60], dtype=np.int32),
            fragment_strands=np.array(strands),
            max_frag_len=511,
            length=100,
        )

    def test_opposite_strands_collapse_by_default(self):
        out = self._fa(["+", "-"]).drop_duplicate_fragments()
        assert out.n_fragments == 1

    def test_opposite_strands_both_survive_with_include_strand(self):
        out = self._fa(["+", "-"]).drop_duplicate_fragments(include_strand=True)
        assert out.n_fragments == 2
        assert sorted(out.fragment_strands.tolist()) == ["+", "-"]

    def test_same_strand_collapses(self):
        assert self._fa(["+", "+"]).drop_duplicate_fragments().n_fragments == 1

    def test_include_strand_false_is_default(self):
        fa = self._fa(["+", "-"])
        explicit = fa.drop_duplicate_fragments(include_strand=False)
        assert explicit.n_fragments == fa.drop_duplicate_fragments().n_fragments == 1

    @pytest.mark.parametrize("strands", [["+", "-"], ["+", "+"], ["-", "-"]])
    def test_strand_blind_key_collapses(self, strands):
        out = self._fa(strands).drop_duplicate_fragments(include_strand=False)
        assert out.n_fragments == 1
        assert (out.starts_0[0], out.stops_0[0]) == (10, 60)

    def test_strand_blind_key_keeps_distinct_coordinates(self):
        fa = FragmentArray(
            np.array([10, 10, 11, 10], dtype=np.int32),
            np.array([60, 60, 60, 61], dtype=np.int32),
            fragment_strands=np.array(["+", "-", "-", "+"]),
            max_frag_len=511,
            length=100,
        )
        out = fa.drop_duplicate_fragments(include_strand=False)
        assert sorted(zip(out.starts_0.tolist(), out.stops_0.tolist())) == [
            (10, 60), (10, 61), (11, 60)]
        assert fa.drop_duplicate_fragments().n_fragments == 3
        assert fa.drop_duplicate_fragments(include_strand=True).n_fragments == 4


class TestCalcTssCovBiasStrand:
    def test_parameters_after_fa_are_keyword_only(self):
        with pytest.raises(TypeError):
            calc_tss_cov_bias(_rfa(0, PLUS_FRAGS, "+"), (0, 500))

    @pytest.mark.parametrize("oriented", [False, True], ids=["genomic", "oriented"])
    @pytest.mark.parametrize("gene_strand", ["+", "-"])
    def test_mirror_genes_score_identically(self, gene_strand, oriented):
        frags = PLUS_FRAGS if gene_strand == "+" else _mirror(PLUS_FRAGS)
        fa = _rfa(0, frags, gene_strand)
        if oriented:
            fa = fa.make_data_direction_match_strand()
        out = calc_tss_cov_bias(fa, fl_frac=(0, 500))
        assert dict(out) == EXPECTED

    @pytest.mark.parametrize("oriented", [False, True], ids=["genomic", "oriented"])
    @pytest.mark.parametrize("gene_strand", ["+", "-"])
    def test_mirror_genes_dedup_identically(self, gene_strand, oriented):
        frags = DUP_FRAGS if gene_strand == "+" else _mirror(DUP_FRAGS)
        fa = _rfa(0, frags, gene_strand)
        if oriented:
            fa = fa.make_data_direction_match_strand()
        out = calc_tss_cov_bias(fa, fl_frac=(0, 500))
        assert dict(out) == DUP_EXPECTED

    def test_offset_parameter(self):
        # offset 3000: only midpoints >= 8000 count -> sense 1, antisense 1.
        out = calc_tss_cov_bias(_rfa(0, PLUS_FRAGS, "+"), fl_frac=(0, 500), offset=3000)
        assert dict(out) == {"sense_cov": 1.0, "anti_sense_cov": 1.0}

    def test_make_tss_exp_vs_bias_df_single_and_merged_groups(self):
        # Bin [1, 10) merges two "+" genes into a FragmentArray; bin [10, 100)
        # keeps one "+" gene as a RegionFragmentArray ("-" rows are dropped).
        # Each gene: antisense 1, sense 2 -> (1 - 2) / 3.
        import pandas as pd
        from fragmentomics_tools.analysis.strand_bias import make_tss_exp_vs_bias_df

        df = pd.DataFrame(dict(
            label=["a"] * 4,
            expression=[5, 5, 50, 50],
            strand=["+", "+", "+", "-"],
            fragment_array=[
                _rfa(0, PLUS_FRAGS, "+"),
                _rfa(20_000, PLUS_FRAGS, "+"),
                _rfa(40_000, PLUS_FRAGS, "+"),
                _rfa(60_000, PLUS_FRAGS, "-"),
            ],
        ))
        out = make_tss_exp_vs_bias_df(df, fl_bnds=[(0, 500)])[("a", (0, 500))]
        assert out.loc[1.0] == pytest.approx(-1 / 3)
        assert out.loc[2.0] == pytest.approx(-1 / 3)
        assert out.drop([1.0, 2.0]).isna().all()

    def test_make_tss_exp_vs_bias_df_dedups_each_gene_before_merging(self):
        # Gene A carries PLUS_FRAGS (downstream: sense 2, antisense 1). Gene B
        # carries one sense fragment at the local coordinates of A's antisense
        # fragment, (8200, 8300). The two are different molecules, so both
        # count: sense 2 + 1 = 3, antisense 1 -> (1 - 3) / 4 = -0.5.
        import pandas as pd
        from fragmentomics_tools.analysis.strand_bias import make_tss_exp_vs_bias_df

        df = pd.DataFrame(dict(
            label=["a"] * 2,
            expression=[5, 5],
            strand=["+", "+"],
            fragment_array=[
                _rfa(0, PLUS_FRAGS, "+"),
                _rfa(20_000, [(8200, 8300, "+")], "+"),
            ],
        ))
        out = make_tss_exp_vs_bias_df(df, fl_bnds=[(0, 500)])[("a", (0, 500))]
        assert out.loc[1.0] == pytest.approx(-0.5)


class TestBuildCoverageCountsPositions:
    def _fa(self):
        return _rfa(0, [(10, 60, "+"), (20, 70, "-")], "+", length=100)

    def test_default_builds_all_positions(self):
        out = self._fa().build_coverage_counts()
        assert list(out.index.names) == ["strand", "fl_band", "position"]
        assert out.index.get_level_values("position").tolist() == [
            "first", "last", "midpoint"] * 2

    def test_positions_subset(self):
        fa = self._fa()
        full = fa.build_coverage_counts()
        out = fa.build_coverage_counts(positions=["midpoint"])
        assert out.index.get_level_values("position").tolist() == ["midpoint"] * 2
        for key, arr in out.items():
            np.testing.assert_array_equal(arr, full[key])

    def test_unknown_position_raises(self):
        with pytest.raises(ValueError, match="Unknown positions"):
            self._fa().build_coverage_counts(positions=["mid"])

    def test_bare_str_positions_raises(self):
        with pytest.raises(TypeError):
            self._fa().build_coverage_counts(positions="midpoint")

    def test_empty_positions_raises(self):
        with pytest.raises(ValueError):
            self._fa().build_coverage_counts(positions=[])


class TestCalcGeneCovBiasStrand:
    # offset 5000 trims the gene's 5' half: only PLUS_FRAGS midpoints >= 5000
    # count, which is the same hand count as EXPECTED.
    @pytest.mark.parametrize("oriented", [False, True], ids=["genomic", "oriented"])
    @pytest.mark.parametrize("gene_strand", ["+", "-"])
    def test_mirror_genes_score_identically(self, gene_strand, oriented):
        frags = PLUS_FRAGS if gene_strand == "+" else _mirror(PLUS_FRAGS)
        fa = _rfa(0, frags, gene_strand)
        if oriented:
            fa = fa.make_data_direction_match_strand()
        out = calc_gene_cov_bias(fa, (0, 500), offset=5000)
        assert out.to_dict() == EXPECTED

    @pytest.mark.parametrize("oriented", [False, True], ids=["genomic", "oriented"])
    @pytest.mark.parametrize("gene_strand", ["+", "-"])
    def test_mirror_genes_dedup_identically(self, gene_strand, oriented):
        frags = DUP_FRAGS if gene_strand == "+" else _mirror(DUP_FRAGS)
        fa = _rfa(0, frags, gene_strand)
        if oriented:
            fa = fa.make_data_direction_match_strand()
        out = calc_gene_cov_bias(fa, (0, 500), offset=5000)
        assert out.to_dict() == DUP_EXPECTED

    def test_zero_offset_counts_whole_gene(self):
        # Hand count over all PLUS_FRAGS: sense 3, antisense 2.
        out = calc_gene_cov_bias(_rfa(0, _mirror(PLUS_FRAGS), "-"), (0, 500))
        assert out.to_dict() == {"sense_cov": 3.0, "anti_sense_cov": 2.0}

    def test_strandless_region_raises(self):
        with pytest.raises(TypeError):
            calc_gene_cov_bias(_rfa(0, PLUS_FRAGS, "."), (0, 500))

