# Test data

Real pw.x outputs, copied so that `tests/test_parser.py` also runs on the cluster, where the
original folders do not exist. Do not edit them: the tests compare with numbers read from these files.

| File | Origin | Why it is here |
|---|---|---|
| `Au111_slab_9_relax.pwo` | `Au_Interface/slab_layers_vacuum_conv/prova_tight_thr.pwo` (QE 7.1) | relax of a 9-layer Au(111) slab: 12 energies (first = unrelaxed), final block printed twice |
| `Au_scf_ecut100.pwo` | XBulk `tests/data` (`Au_Interface/step_1`, QE 7.4.1) | normal scf with pressure |
| `CH4_relax_scf_failed.pwo` | XBulk `tests/data` (`molecules/CH4_ecut_50_relax.pwo`) | "convergence NOT achieved", yet "JOB DONE" |
| `input_error.pwo` | XBulk `tests/data` (QE 7.1) | pw.x error block |
