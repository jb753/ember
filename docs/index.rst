ember
=====

An 'Enhanced Multi-Block solvER' for turbomachinery computational fluid
dynamics, written by `James Brind <https://jamesbrind.uk/>`_ at the `Whittle Laboratory <https://whittle.eng.cam.ac.uk/>`_, University of Cambridge.
Solves the compressible Reynolds-averaged Navier-Stokes equations on
multi-block structured meshes, using an evolution of the fast and robust Denton
algorithms. Pre- and post-processing is handled through a numpy-like Python
interface, while the heavy computations run through compiled Fortran for speed.

.. container:: front-row

   .. figure:: _static/front/hmesh.svg
      :alt: Mach number contours on the skewed H-mesh around a turbine blade
            leading edge.

      Robust

   .. figure:: _static/front/speed.svg
      :alt: Loss against wall time on a duct; ember converges 5 times sooner
            than TBLOCK.

      Fast

   .. figure:: _static/front/turbine.svg
      :alt: Mid-span Mach number through a stator, rotor and stator.

      Multistage

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   install
   auto_examples/index
   benchmarks

.. toctree::
   :maxdepth: 3
   :caption: Reference manual

   coordinate_system
   api/fluid
   api/realgas_fit
   api/block
   api/block_util
   api/set_iterative
   api/grid
   api/communicators
   api/patch
   api/average
   api/cut
   api/unstructured
   api/solver
   api/implicit
   api/transport
   api/convergence_history
   plugins
   api/perturbation
   api/util
   api/yaml_util
   references
   changelog

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
