"""U4 (dataframe.py): collapse duplicated bodies. Each replacement keeps the
public signature and the raised exception types/messages."""
import pathlib
import sys

p = pathlib.Path(sys.argv[1]) / "fragmentomics_tools/dataframe.py"
s = p.read_text()
reps = [
# (a) split_on_contig is split_on_column("contig", ...): same query, same message.
("""    def split_on_contig(self, contig_groups):
        # fix any string/bytes contigs
        contig_groups = [
            [x] if (isinstance(x, str) or isinstance(x, bytes)) else x
            for x in contig_groups
        ]

        # make sure that no chromosomes are in multiple groups
        all_chroms = set(chain.from_iterable(contig_groups))
        if sum(len(x) for x in contig_groups) != len(all_chroms):
            raise ValueError(
                f"contigs in groups must not overlap (saw '{contig_groups}')"
            )

        dfs = []
        for contigs in contig_groups:
            dfs.append(self.query("contig in @contigs"))

        return dfs
""", """    def split_on_contig(self, contig_groups):
        return self.split_on_column("contig", contig_groups)
"""),
("""        dfs = []
        for values in value_groups:
            # NOTE: this was `self.query("column_name in @values")` -- a literal
            # string, so it looked for a column actually named "column_name"
            # and the parameter was never used. The method could never have
            # worked for any input.
            dfs.append(self.query(f"{column_name} in @values"))

        return dfs
""", """        return [self.query(f"{column_name} in @values") for values in value_groups]
"""),
# (b) one copy of detach_h5 / close_handles for both sample frames.
("""class SampleAndRegionDataFrame(RegionDataFrame):

    def detach_h5(self):
        \"\"\"Replace live FragmentsH5 handles with their file paths.

        After detaching, the object can be pickled portably. If the stored
        paths still resolve on the current system, load_fragment_arrays will
        transparently re-open them.
        \"\"\"
        _detach_h5_inplace(self)
        return self

    def close_handles(self):
        \"\"\"Close all live HDF5 handles and replace them with file paths.

        See :func:`_close_h5_handles` for the ownership contract: handles
        are shared across rows and slices, so closing here invalidates the
        handle in every DataFrame that shares it.
        \"\"\"
        _close_h5_handles(self)
        return self
""", """class _FragH5Handles:
    \"\"\"``frag_h5`` handle management shared by the two sample frames.\"\"\"

    def detach_h5(self):
        \"\"\"Replace live FragmentsH5 handles with their file paths, in place.

        The frame then pickles portably, and load_fragment_arrays re-opens
        paths that still resolve. Build any FlDist BEFORE detaching: it is
        derived from the live handles.
        \"\"\"
        _detach_h5_inplace(self)
        return self

    def close_handles(self):
        \"\"\"Close all live HDF5 handles and replace them with file paths.

        See :func:`_close_h5_handles` for the ownership contract: handles
        are shared across rows and slices, so closing here invalidates the
        handle in every DataFrame that shares it.
        \"\"\"
        _close_h5_handles(self)
        return self


class SampleAndRegionDataFrame(_FragH5Handles, RegionDataFrame):
"""),
("""class SampleDataFrame(DataFrameBase):
    # Must stay a LIST, even though it is empty. The base class uses a tuple
    # to avoid a shared mutable default, but pandas concatenates _metadata
    # with a list during propagation, and `tuple + list` is a TypeError.
    # Inheriting the base's `()` here breaks pickling after detach_h5.
    _metadata = []

    # NOTE: constructing a SampleDataFrame does NOT build a fragment-length
    # distribution. Call `FlDist.init_from_sdf(sdf)` where you need one.
    # Building it here coupled two unrelated things, and the guard deciding
    # whether to build inspected only `iloc[0]`, so a mixed frag_h5 column
    # either crashed inside FlDist or silently dropped the distribution for
    # every sample.

    def detach_h5(self):
        \"\"\"Replace live FragmentsH5 handles with their file paths.

        After detaching, the object can be pickled portably. Build any
        FlDist you need BEFORE detaching -- it is derived from the live
        handles, and this leaves only paths behind.
        \"\"\"
        _detach_h5_inplace(self)
        return self

    def close_handles(self):
        \"\"\"Close all live HDF5 handles and replace them with file paths.

        See :func:`_close_h5_handles` for the ownership contract: handles
        are shared across rows and slices, so closing here invalidates the
        handle in every DataFrame that shares it.
        \"\"\"
        _close_h5_handles(self)
        return self

""", """class SampleDataFrame(_FragH5Handles, DataFrameBase):
    # Must stay a LIST, even though it is empty. The base class uses a tuple
    # to avoid a shared mutable default, but pandas concatenates _metadata
    # with a list during propagation, and `tuple + list` is a TypeError.
    # Inheriting the base's `()` here breaks pickling after detach_h5.
    _metadata = []

    # Construction does not build a fragment-length distribution; call
    # `FlDist.init_from_sdf(sdf)` where you need one.

"""),
# (c) sequence getters: one call each instead of a re-spelled keyword list.
("""        return self._get_seq(
            fasta_path,
            "bytearray",
            reverse_complement_sequence_if_minus_strand=reverse_complement_sequence_if_minus_strand,
            left_pad=left_pad,
            right_pad=right_pad,
            verbose=verbose,
        )
""", """        return self._get_seq(fasta_path, "bytearray",
                             reverse_complement_sequence_if_minus_strand,
                             left_pad, right_pad, verbose)
"""),
("""        return self._get_seq(
            fasta_path,
            "one_hot_encoded",
            reverse_complement_sequence_if_minus_strand=reverse_complement_sequence_if_minus_strand,
            left_pad=left_pad,
            right_pad=right_pad,
            verbose=verbose,
        )
""", """        return self._get_seq(fasta_path, "one_hot_encoded",
                             reverse_complement_sequence_if_minus_strand,
                             left_pad, right_pad, verbose)
"""),
("""        assert seq_type in ["one_hot_encoded", "bytearray"]
        if seq_type == "one_hot_encoded":
            name = "one_hot_encoded_sequence"
        elif seq_type == "bytearray":
            name = "sequence"
""", """        assert seq_type in ["one_hot_encoded", "bytearray"]
        if seq_type == "one_hot_encoded":
            name = "one_hot_encoded_sequence"
        else:
            name = "sequence"
"""),
("""                    "bytes yourself."
                )
        else:
            assert False, "UNREACHABLE"
""", """                    "bytes yourself."
                )
"""),
# (d) parallel_apply: one pass classifies the records.
("""        if n_workers == 1:
            indices = []
            records = []
            for idx in tqdm(range(self.shape[0]), disable=(not verbose)):
                indices.append(idx)
                records.append(fn(self.iloc[idx]))
        else:""", """        if n_workers == 1:
            indices = list(range(self.shape[0]))
            records = [fn(self.iloc[i]) for i in tqdm(indices, disable=(not verbose))]
        else:"""),
("""        # Reject a partially-DataFrame result rather than falling through to the
        # row branch, where each DataFrame would be stuffed into a cell as a
        # Series and the output would be quietly garbage.
        # fn returning None is a common mistake (a fn that mutates and forgets
        # to return). Left alone it surfaces as "'NoneType' object is not
        # iterable" from the DataFrame constructor, which names neither fn nor
        # the row.
        #
        # The kind tally distinguishes Series from plain rows as well as from
        # DataFrames. An earlier version only counted DataFrames, so a fn
        # returning a Series for some rows and a dict for others slipped past
        # and died in pandas with "'dict' object has no attribute 'dtype'" --
        # which names neither fn nor the contract it broke.
        n_none = 0
        kinds = set()
        for x in records:
            if x is None:
                n_none += 1
            elif isinstance(x, pd.DataFrame):
                kinds.add("DataFrame")
            elif isinstance(x, pd.Series):
                kinds.add("Series")
            else:
                kinds.add("row")

        if n_none:""", """        # Refuse None and mixed kinds here, naming the contract. Left to pandas
        # they fail with messages that name neither fn nor the row, or (mixed
        # DataFrame/row) produce a quietly malformed frame.
        n_none = sum(x is None for x in records)
        kinds = {
            "DataFrame" if isinstance(x, pd.DataFrame)
            else "Series" if isinstance(x, pd.Series) else "row"
            for x in records if x is not None
        }
        if n_none:"""),
("""        # if everything is a data frame
        if all(isinstance(x, pd.DataFrame) for x in records):
            # concatanate all records into a dataframe
            index_col = "original_index"
            if any(index_col in x.columns for x in records):
                # previously a bare `assert`, which both crashed the caller and
                # vanishes under `python -O`
                raise ValueError(""", """        if kinds == {"DataFrame"}:
            index_col = "original_index"
            if any(index_col in x.columns for x in records):
                raise ValueError("""),
# (e) from_beds_merged: same three checks, same messages.
("""        assert isinstance(in_bed_files, list) and all(
            isinstance(f, str) for f in in_bed_files
        ), "Must pass a peak BED file or a list of BED files"
        assert numpy.all(
            [
                f.lower().endswith(
                    (".bed", ".bed.gz", ".bed.npk.gz", ".narrowpeak")
                )
                for f in in_bed_files
            ]
        ), "All files must be BED files"
""", """        assert isinstance(in_bed_files, list) and all(
            isinstance(f, str) for f in in_bed_files
        ), "Must pass a peak BED file or a list of BED files"
        bed_exts = (".bed", ".bed.gz", ".bed.npk.gz", ".narrowpeak")
        assert all(f.lower().endswith(bed_exts) for f in in_bed_files), \\
            "All files must be BED files"
"""),
# (f) center_regions_on_tf_motif: one TFConv1D call; the inner no_grad nested an outer one.
("""        if pfms is not None:
            tf_conv = TFConv1D(
                tf_width=target_len,
                only_logo=True,
                output_both_strands=True,
                channels=4,
                pfms=pfms,
                shuffle_motifs=shuffle_tf_motif,
                shuffle_seed=shuffle_tf_seed,
            ).eval()
        else:
            tf_conv = TFConv1D(
                tf_width=target_len,
                only_logo=True,
                output_both_strands=True,
                channels=4,
                default_jaspar=default_jaspar,
                tfs=set(target_tfs),
                shuffle_motifs=shuffle_tf_motif,
                shuffle_seed=shuffle_tf_seed,
            ).eval()
""", """        motifs = (dict(pfms=pfms) if pfms is not None
                  else dict(default_jaspar=default_jaspar, tfs=set(target_tfs)))
        tf_conv = TFConv1D(
            tf_width=target_len,
            only_logo=True,
            output_both_strands=True,
            channels=4,
            shuffle_motifs=shuffle_tf_motif,
            shuffle_seed=shuffle_tf_seed,
            **motifs,
        ).eval()
"""),
("""            for sequences in tqdm(sdl, disable=quiet):
                with torch.no_grad():
                    sequences_gpu = sequences.to(tf_conv.kernel_f.device)
                    res = tf_conv(sequences_gpu)
                    scores_v, _ = res.max(dim=1)
                    (max_v, max_i) = (scores_v * 1).max(dim=-1)  # type: torch.Tensor
                    pos_strand: torch.Tensor = max_v[:, 0] > max_v[:, 1]
                    top_scores: torch.Tensor = max_v[:, 1].clone()
                    top_idx: torch.Tensor = max_i[:, 1].clone()
                    top_scores[pos_strand] = max_v[pos_strand, 0]
                    top_idx[pos_strand] = max_i[pos_strand, 0]
                    max_scores.append(top_scores.cpu())
                    max_idxs.append(top_idx.cpu())
                    max_strands.append(pos_strand.cpu())
""", """            for sequences in tqdm(sdl, disable=quiet):
                sequences_gpu = sequences.to(tf_conv.kernel_f.device)
                res = tf_conv(sequences_gpu)
                scores_v, _ = res.max(dim=1)
                (max_v, max_i) = (scores_v * 1).max(dim=-1)  # type: torch.Tensor
                pos_strand: torch.Tensor = max_v[:, 0] > max_v[:, 1]
                top_scores: torch.Tensor = max_v[:, 1].clone()
                top_idx: torch.Tensor = max_i[:, 1].clone()
                top_scores[pos_strand] = max_v[pos_strand, 0]
                top_idx[pos_strand] = max_i[pos_strand, 0]
                max_scores.append(top_scores.cpu())
                max_idxs.append(top_idx.cpu())
                max_strands.append(pos_strand.cpu())
"""),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
p.write_text(s)
print("u4 ok")
