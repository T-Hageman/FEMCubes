Strong Scaling of the Cohesive Plate
====================================

This benchmark considers the parallel performance of FEMCubes for a fracture
problem with adaptive mesh refinement. Rather than demonstrating a model, it
measures how the run time of a single problem decreases as the number of MPI
ranks is increased (strong scaling), and which parts of the solution
procedure limit this decrease. As the problem size is fixed, ideal scaling
would halve the run time with every doubling of the number of ranks; the
deviation from this ideal shows which operations do not distribute their work
evenly, or whose communication outweighs the work per rank.

Set-up
------

The benchmark runs the ``full_plate`` case of
``examples/fracture/cohesive_phasefield.py`` (see
:doc:`../fracture/cohesive_phasefield`) unchanged, apart from switching off
field files and movies.

The driver runs the whole sweep of rank counts twice, first with plotting
(the final figures are saved) and then without (``--plotting`` selects one of
the two). Each run is launched as a separate MPI job, with one thread per
rank: OpenMP (which also threads the direct solver MUMPS
:cite:p:`Amestoy2001,Amestoy2019`) and the BLAS library are limited to one
thread. The run time of a run is the sum of the maximum set-up, JIT
warm-up and solve wall times over all ranks; MPI start-up and Python import
time are recorded separately.

Options
-------

``--cores N [N ...]``
   rank counts to run (default: every even count from 56 down to 2);
``--repetitions``
   independent repetitions at each rank count (default 1);
``--end-time``
   stop the plate at this time instead of its full end time, for short
   studies;
``--linear-solver``
   ``LU`` (default), ``GMRES``, ``GAMG`` or ``FIELDSPLIT``;
``--plotting``
   ``both`` (default), ``on`` or ``off``: the sweeps to run, with and without
   plotting, or only one of them;
``--output-dir``
   folder for the results (default
   ``benchmarks/results/scaling_cohesive_elastic``);
``--resume``
   reuse the per-run results already in the output folder;
``--mpiexec``, ``--launcher-arg``
   the MPI launcher and extra arguments for it;
``--reference CSV`` / ``--no-reference``
   compare with another stored study, or skip the comparison.

Running
-------

Run the driver with plain Python, not under ``mpirun``; it launches the MPI
runs itself:

.. code-block:: bash

   # complete study: every even rank count from 56 down to 2
   python benchmarks/scaling_cohesive_elastic.py

   # a short check: three rank counts, stopped before the cracks start
   python benchmarks/scaling_cohesive_elastic.py --cores 2 4 8 --end-time 60

The output folder receives ``scaling_results.csv`` (one row per plotting mode
and rank count: run times, the breakdown into phases, call counts, final cell
and degree-of-freedom counts and the number of refinement events), one JSON
file per run, and the figures ``runtime_vs_cpu_cores.png``,
``runtime_breakdown_vs_cpu_cores.png`` and
``assembly_breakdown_vs_cpu_cores.png``. Each run is compared with the
reference study ``benchmarks/reference/scaling_cohesive_elastic/scaling_results.csv``
if that file exists; runs more than 10 % slower are reported as regressions.

The complete study runs the plate to its end, which the displacement control
brings forward once the force has dropped below 10 % of its peak (here
:math:`t = 211.4\,\text{s}`, after 77 steps), 2 x 28 times, from 56 ranks
down to 2. With ``--end-time 60``, the plate stops before the cracks start
(after 6 steps), and each run takes under a minute.

Results
-------

We first consider the complete plate, without plotting, on 1 to 16 ranks of
one workstation (Intel Xeon w9-3495X, 56 cores, one thread per rank)::

   python benchmarks/scaling_cohesive_elastic.py --cores 16 12 8 4 2 1 --plotting off

Every run solves the same sequence of problems: the same 77 time steps and
3164 linear systems at every rank count, with adaptive refinement increasing
the mesh from 2040 to 24 690 cells in 57 refinement events. All of these
events fall in steps 7 to 24, while the cracks grow, such that 40 % of the
linear systems are solved on the final mesh, with about 248 000 degrees of
freedom.

.. figure:: ../../_static/examples/scaling_cohesive_elastic/runtime_vs_cpu_cores.png
   :width: 70%
   :align: center

   Run time against the number of ranks, compared with ideal scaling.

.. figure:: ../../_static/examples/scaling_cohesive_elastic/runtime_breakdown_vs_cpu_cores.png
   :width: 100%
   :align: center

   Run time split into the phases of the solution procedure.

The run time, shown in the first figure, drops from 33 minutes on one rank
to 5.4 minutes on 16 ranks. The parallel efficiency (the speed-up divided by
the number of ranks) is 87 % on two ranks and 74 % on four, but falls to 60 %
on eight and below 40 % on 16 ranks, where doubling the number of ranks from
eight reduces the run time by less than a quarter. The breakdown into phases
shows that this loss is caused by the linear solver, while the assembly
scales well. Form evaluation and local element assembly are element-local
operations, and since the refined mesh is repartitioned after every
refinement, each rank keeps a near-equal share of this work: both speed up
by a factor of about 9.5 on 16 ranks. The assembly as a whole speeds up by a
factor of 8.8, the difference being the exchange of entries shared between
ranks, which grows from under a second to 11 s. In contrast, the direct
solver MUMPS factorizes the full system in every Newton iteration, and its
parallel efficiency is limited by the top levels of the nested-dissection
elimination tree :cite:p:`George1973`: the dense separator blocks at these
levels are shared by all ranks, such that their factorization requires
communication rather than distributing the work. The 248 000 degrees of
freedom of the final mesh are split over the displacement and phase-field
steps, such that the largest linear system has about 149 000 unknowns, fewer
than 10 000 per rank on 16 ranks, and the work per rank becomes too small to
outweigh this communication. As a result, the linear solve only speeds up
by a factor of five on 16 ranks, and its share of the run time grows from
47 % on one rank to 58 %. Similarly, the time spent on mesh refinement does
not reduce beyond eight ranks, as each refinement event rebuilds and
redistributes the mesh collectively, although it remains below 4 % of the
total.

These results indicate that problems of this size are solved most efficiently
on four to eight ranks, and that larger rank counts are only beneficial when
the system is large enough for the direct solver to retain sufficient work
per rank.

Next, we consider a larger system: the same plate with half the phase-field
length scale, :math:`\ell = 5\,\text{mm}`, for which the refinement target
and the crack growth per step are halved as well
(``benchmarks/scaling_cohesive_elastic_half_ell.py``). The simulation starts
from the same mesh, but the refined crack bands contain twice as many
elements: after 97 refinement events, the final mesh has 50 089 cells and
502 535 degrees of freedom, and the largest linear system has about 302 000
unknowns. The plate ends at :math:`t = 310.4\,\text{s}`, after 102 steps.
This study was performed on 2 to 56 ranks of the same workstation::

   python benchmarks/scaling_cohesive_elastic_half_ell.py --plotting off

Unlike in the first study, the runs do not all solve exactly the same
sequence of problems. The partition changes the order in which
contributions are summed and the system is factorized, and with it the
rounding of the solution and the number of Newton iterations in some steps,
such that the number of linear systems varies between 4478 and 4523. On 8
and 32 ranks, these differences lead to Newton's method failing to
converge within 50 iterations in step 99, after which the time step is
reduced and four more steps are needed, for 4606 linear systems. As the end time is set by the drop in force, which
precedes this failure, all runs end at the same time with the same final
mesh size, and their work differs by less than 3 %.

.. figure:: ../../_static/examples/scaling_cohesive_elastic/half_ell_runtime_vs_cpu_cores.png
   :width: 70%
   :align: center

   Run time against the number of ranks for half the length scale, compared
   with ideal scaling from two ranks.

.. figure:: ../../_static/examples/scaling_cohesive_elastic/half_ell_runtime_breakdown_vs_cpu_cores.png
   :width: 100%
   :align: center

   Run time split into the phases of the solution procedure, for half the
   length scale.

The larger system retains a higher parallel efficiency: relative to two
ranks, the efficiency is 91 % on four ranks, 75 % on eight and 55 % on 16,
against 85 %, 69 % and 44 % for the first study on the same rank counts.
The run time decreases from 62 minutes on two ranks to 12 minutes on 24
ranks, a speed-up of 5.2, and then remains between 710 s and 740 s up to 48
ranks. The breakdown shows why: from 24 to 48 ranks, the assembly still
speeds up (from 236 s to 177 s, 9.8 times faster than on two ranks), but
the linear solver reaches its minimum of 449 s on 24 ranks and takes about
490 s on 32 and 48 ranks, such that the two changes cancel. The share of
the solver in the run time grows from 51 % on two ranks to 69 % on 48.

The solver stops gaining at a similar amount of work per rank in both
studies. From 8 to 12 ranks in the first study, and from 16 to 24 ranks in
the second, the largest system goes from about 18 700 to 12 500 unknowns
per rank, and in both cases the solver time decreases by only 12 to 13 %,
where ideal scaling would reduce it by a third. This points to the work per
rank, rather than the number of ranks, as the limit of the direct solver:
once each rank holds fewer than about 15 000 unknowns, the communication in the
separator blocks shared by all ranks outweighs the work that is
distributed. A limit set by the hardware, such as the memory bandwidth of
the workstation, would instead appear at the same number of ranks in both
studies.

On 56 ranks, the run time rises to 1057 s. Here every phase is slower than
on 48 ranks, not only the solver: the linear solve and the assembly take
about 45 % longer, and the refinement 70 % longer. As the element-local
part of the assembly has less work per rank on 56 ranks than on 48, this
slowdown is not caused by the algorithms but by the workstation: with all
56 cores in use, the ranks share them with the driver and the operating
system, and a rank that is interrupted delays all others at the next
collective operation. Runs should therefore leave a few cores of the
machine free.

These two studies show that the number of ranks that can be used efficiently
grows with the size of the problem, as the direct solver gains little once
each rank holds fewer than about 15 000 unknowns of the largest system. For
the larger plate, 16 ranks give 84 % of the attainable speed-up at an
efficiency of 55 %, and more than 24 ranks give no further gain. Larger
problems, or runs on more than a few tens of ranks, would therefore benefit
from an iterative solver with a scalable preconditioner. For this fracture
problem such a preconditioner remains to be found: algebraic multigrid
(``GAMG``) does not converge once the cracks have formed, and GMRES with
additive Schwarz preconditioning (``GMRES``) converges but takes about 2.5
times longer than the direct solver on the same ranks.

References
----------

.. bibliography::
   :filter: docname in docnames

Source code
-----------

The benchmark is ``benchmarks/scaling_cohesive_elastic.py`` (about 100
lines), which only defines the case: it subclasses ``ScalingStudy`` and
builds the ``full_plate`` parameters of the example. The
driver, timing collection, CSV file, figures and reference comparison are in
``benchmarks/scaling_study.py`` (about 1400 lines), shared with any other
scaling benchmark; ``benchmarks/README.md`` shows how to write a new case.
Neither file is reproduced here.
