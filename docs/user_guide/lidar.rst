.. _sec-user_guide-lidar:

LiDAR simulation
================

Eradiate can simulate the range-resolved signal (or *waveform*) recorded by a
LiDAR over any scene: bare surfaces, vegetation, atmospheres, or a combination
of those. To do so, add a :class:`.LidarMeasure` to an experiment:

.. code:: python

   import eradiate
   from eradiate import unit_registry as ureg

   eradiate.set_mode("mono_double")

   exp = eradiate.experiments.CanopyExperiment(
       canopy=eradiate.scenes.biosphere.DiscreteCanopy.homogeneous(
           lai=3.0,
           leaf_radius=0.1 * ureg.m,
           l_horizontal=60.0 * ureg.m,
           l_vertical=20.0 * ureg.m,
       ),
       surface={"type": "lambertian", "reflectance": 0.2},
       measures={
           "type": "lidar",
           "srf": {"type": "delta", "wavelengths": 1064.0 * ureg.nm},
           "origin": [0, 0, 1000] * ureg.m,
           "target": [0, 0, 0] * ureg.m,
           "divergence": 5.0 * ureg.mrad,
           "fov": 20.0 * ureg.mrad,
           "range_min": 975.0 * ureg.m,
           "range_max": 1005.0 * ureg.m,
           "range_bins": 200,
           "spp": 1000000,
       },
   )
   result = eradiate.run(exp)
   result.signal.squeeze().plot()

A double-precision mode is required. The laser is the only light source, and the
``illumination`` parameter of the experiment is ignored.

Scans
-----

An experiment supports a single LiDAR measure, but this measure can fire many
pulses. To do so, set ``origin``, ``target`` or both to arrays of shape (N, 3),
with one row per pulse:

.. code:: python

   x = np.linspace(-20, 20, 81)
   measure = {
       "type": "lidar",
       "origin": [0, 0, 1000] * ureg.m,
       "target": np.column_stack([x, 0 * x, 0 * x]) * ureg.m,
       "batches": 2,
       "spp": 256,
       # ...
   }

Results then have a ``pulse`` dimension. Pulses are processed in parallel, which
is much faster than running one experiment per pulse. Four settings control the
cost of a scan:

* ``spp`` is the number of samples *per pulse*. A few hundred are usually enough
  to locate echoes.
* ``batches`` can be reduced to 2, the minimum required to estimate the variance.
  Memory usage is proportional to the number of pulses, batches and range gates.
* The ``rr_factor`` parameter of the :class:`.LidarIntegrator` is the highest
  probability of continuing a path after each scattering event. Lower values,
  *e.g.* 0.7, speed up scans of vegetation but make multiple scattering noisier.
* If only single scattering matters, set the ``max_depth`` parameter of the
  integrator to 2.

Results
-------

All variables are indexed by range. Two-way travel time is available as the
``time`` coordinate.

``signal``, ``signal_var``
    Fraction of the pulse energy received per range gate, and the variance of
    this estimate.

``signal_single``, ``signal_multiple``
    Contributions of single and multiple scattering to the signal. Reflection by
    a surface counts as a scattering event.

``attenuated_backscatter``
    Signal :math:`S` corrected for range :math:`r`, aperture area :math:`A` and
    gate width :math:`\Delta r`: :math:`\beta = S r^2 / (A \Delta r)`.

``depolarization_ratio``
    Ratio :math:`(I - Q) / (I + Q)`, in polarized modes only. It is the usual
    linear depolarization ratio if the laser is polarized along the ``up`` axis
    of the instrument, which is the default.

In polarized modes, signal variables have an additional ``stokes`` dimension.

.. note::

   Leaves and Lambertian surfaces are modelled as ideal depolarizers: their
   depolarization ratio is always 1.

Method
------

The signal is computed by tracing light paths from the laser and connecting each
scattering event to the receiver (*local estimate*), as done by *e.g.* the McRALI
code :cite:`Szczap2021McRALI`. Contributions are then sorted by path length.
Comparable waveforms are produced by the DART-Lux model
:cite:`Yang2022ComprehensiveLidarSimulation` with bidirectional path tracing.

Strongly peaked phase functions make local estimates noisy. The
:class:`.LidarIntegrator` supports the same variance reduction methods as the
:class:`.EOVolPathIntegrator`, and enables detector directional importance
sampling by default.

The simulated instrument is ideal: the pulse is infinitely short, the receiver is
point-like, and there is no noise or solar background. The effect of a finite
pulse duration can be added by convolving the signal with the pulse shape.
