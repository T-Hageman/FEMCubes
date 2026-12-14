Testing
=======

The tests live next to the code they cover, in a ``tests`` folder of each
sub-package (for example ``src/femcubes/solids/tests``). The example scripts
are covered by smoke tests in ``examples/test_examples.py``.

Running the tests
-----------------

.. code-block:: bash

   # Fast subset: unit-level tests, a few minutes on a workstation
   python -m pytest src -m "not slow and not full_model and not mpi and not examples" -n auto

   # Full suite with coverage, in parallel
   python scripts/run_tests.py

   # One file, one class, or one test
   python -m pytest src/femcubes/solids/tests/test_linear_elastic.py
   python -m pytest src/femcubes/core/mesh/tests/test_mesh_groups.py -k "boundary"

``scripts/run_tests.py`` passes extra arguments on to pytest, and
``--not-full-model`` skips the full-model regressions. The continuous
integration runs the fast subset on every push; the full suite is run locally
before a release.

Set ``OMP_NUM_THREADS=1`` (``source scripts/limit_omp.sh``) when running the
tests in parallel, so that the worker processes do not oversubscribe the
machine.

Test output
-----------

Tests that run a model write output to their ``output_dir``. A test that
does not set one gets a folder of its own, ``femcubes_output`` in its pytest
``tmp_path`` (an autouse fixture of the root ``conftest.py``), so tests
running in parallel never share an output folder and nothing is written into
the working directory. Tests that set ``output_dir``, and the MPI tests whose
subprocesses choose their own folders, are not affected.

The temporary folders are pytest's, under ``/tmp/pytest-of-<user>/``
(``--basetemp`` or ``PYTEST_DEBUG_TEMPROOT`` move them). The settings
``tmp_path_retention_policy = "failed"`` and ``tmp_path_retention_count = 1``
in ``pyproject.toml`` make pytest remove the folder of every passing test at
its end and the folders of earlier runs at the start of the next run, so
after a run only the folders of the tests that failed in it remain, for
inspection: ``pytest-<n>/popen-gw<k>/<test name>/`` with ``pytest-xdist``,
``pytest-<n>/<test name>/`` without. The same applies to the ``tmp_path`` of
every test, and to ``scripts/run_tests.py``, the fast subset and a plain
``pytest`` alike.

Markers
-------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Marker
     - Meaning
   * - ``full_model``
     - Runs a complete physics model through the solver stack. These are the
       regression tests against reference solutions.
   * - ``mpi``
     - Launches ``mpirun`` to check behaviour that depends on rank ownership,
       communication, or distributed meshes.
   * - ``examples``
     - Runs an example script in a reduced configuration.
   * - ``slow``
     - Long-running test outside the other categories.

Unknown markers are an error (``--strict-markers``); add new ones to the
pytest configuration in ``pyproject.toml``.

Writing tests
-------------

* Test the public contract: boundary and subdomain names, model-type strings
  and documented parameters, not raw marker integers or private attributes.
* Mesh tests use the ``Sample_Parameters()`` of the mesh generator instead of
  local parameter objects.
* Every bug fix comes with a regression test.
* Behaviour that depends on the parallel layout gets a dedicated ``mpi`` test.

Coverage
--------

``scripts/run_tests.py`` reports the coverage of the package when
``pytest-cov`` is installed. Use ``# pragma: no cover`` only for defensive or
environment-dependent branches that cannot be reached in a test.
