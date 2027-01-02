# Overview of fsi-3d
We describe a setting of three-dimensional nonlinear fluid-structure interaction and the corresponding solution process 
in the finite element software package deal.II. The fluid equations are transformed via the ALE mapping 
(Arbitrary Lagrangian Eulerian framework) to a reference configuration and these are coupled 
with the structure equations by a monolithic solution algorithm. To construct the ALE mapping, 
we use either a nonlinear harmonic or biharmonic equation. Finite differences are used for temporal discretization. 
The derivation is realized in a general manner that serves for different time stepping schemes. 
Spatial discretization is based on a Galerkin finite element scheme. The nonlinear system is solved by a Newton method. 
Using this approach, the Jacobian matrix is constructed by exact computation of the directional derivatives. 
Therein, the linear systems are either solved MUMPS in a parallel fashion. The implementation using the 
software library package [deal.II](https://dealii.org/) serves for the computation of different fluid-structure configurations. 

# Fluid-Structure-Interaction in deal.II (9.7.0) - fsi-3d

This github version is an extension of the two-dimensional version https://github.com/tommeswick/fsi used in the paper

https://media.archnumsoft.org/10305/

https://doi.org/10.11588/ans.2013.1.10305 

The underlying open-source software library is 

https://www.dealii.org

The latest tested version of this code is based on deal.II version 9.7.0 (Jan 2027). 
Related reference values for FSI1-3d can be found in [Wick, 2011](https://www.sciencedirect.com/science/article/pii/S0045794911000629) and 
[Wick, 2011, Diss.](https://archiv.ub.uni-heidelberg.de/volltextserver/12992/). Moreover, a FSI3-3d configuration was considered in [Failer, Richter, 2020](https://link.springer.com/article/10.1007/s10915-019-01113-y).

# Files, installing and running
This repository contains several cc files with the entire implementation 
(by default the CMakeLists compile step-fsi.cc only) and also mesh files (.inp). 
They can be run as standard tutorial examples in the deal.II library. 
The output is written into *.vtk files for visualization. 
Also txt files as log of the terminal output are added to compare the results.

## MUMPS compile and run
```
$ make release
$ make
$ mpirun -np [number proc] ./step-fsi parameters_FSI_1_2_3_benchmarks.prm
```

## Test cases
Different test cases can be chosen directly in the cc file by test_case = "FSI1" and so forth. All are extensions of the well-known two-dimensional FSI benchmarks implemented in the sister code https://github.com/tommeswick/fsi .
