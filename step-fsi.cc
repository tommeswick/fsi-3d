// Thomas Wick 
// The University of Texas at Austin
// Date: May, 2013

// Extension to 3d

// Version with the biharmonic fluid mesh motion model. The biharmonic 
// equation is written in mixed form with the second displacement variable w, i.e., 
// we have 10 components: v (0-2), u (3-5), p (6), w (7-9).


#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/utilities.h>
#include <deal.II/base/timer.h>  

#include <deal.II/lac/block_vector.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/generic_linear_algebra.h>

// MUMPS is accessed via PETSc or via Trilinos (Amesos), depending on
// what is available in the installation of deal.II. 
// By default, candi installs MUMPS with PETSc, but not with Trilinos.
// The choice can be overridden with -DFSI_USE_TRILINOS.
#if defined(DEAL_II_PETSC_WITH_MUMPS) && !defined(PETSC_USE_COMPLEX) && !defined(FSI_USE_TRILINOS)
#  define FSI_USE_PETSC
#  include <deal.II/lac/petsc_solver.h>
#  include <deal.II/lac/petsc_vector.h>
#elif defined(DEAL_II_WITH_TRILINOS)
#  include <deal.II/lac/trilinos_vector.h>
#  include <Amesos.h>
#  include <Epetra_LinearProblem.h>
#  include <Teuchos_ParameterList.hpp>
#else
#  error "MUMPS is needed via PETSc or Trilinos: please re-configure deal.II"
#endif

// Matrix and vectors of the linear system (as in step-40)
namespace LA
{
#ifdef FSI_USE_PETSC
  using namespace dealii::LinearAlgebraPETSc;
  using DirectSolver = dealii::PETScWrappers::SparseDirectMUMPS;
#else
  using namespace dealii::LinearAlgebraTrilinos;

  // MUMPS via Amesos. We do not use TrilinosWrappers::SolverDirect, because 
  // the control parameters of MUMPS cannot be set therein. 
  class DirectSolver
  {
  public:
    DirectSolver (const dealii::LinearAlgebraTrilinos::MPI::SparseMatrix &matrix)
    {
      problem.SetOperator (const_cast<Epetra_CrsMatrix *>(&matrix.trilinos_matrix()));
      solver.reset (Amesos().Create ("Amesos_Mumps", problem));
      AssertThrow (solver, dealii::ExcMessage ("Trilinos was configured without MUMPS."));
      
      // ICNTL(14): additional workspace in percent
      Teuchos::ParameterList parameters;
      parameters.sublist("mumps").set ("ICNTL(14)", 100);
      solver->SetParameters (parameters);

      AssertThrow (solver->SymbolicFactorization () == 0 && 
		   solver->NumericFactorization () == 0, 
		   dealii::ExcMessage ("The factorization with MUMPS failed."));
    }

    void solve (dealii::LinearAlgebraTrilinos::MPI::Vector &x,
		const dealii::LinearAlgebraTrilinos::MPI::Vector &b)
    {
      problem.SetLHS (&x.trilinos_vector());
      problem.SetRHS (const_cast<Epetra_MultiVector *>(&b.trilinos_vector()));
      AssertThrow (solver->Solve () == 0, dealii::ExcMessage ("MUMPS: solve failed."));
    }

  private:
    // The solver must be destroyed before the problem
    Epetra_LinearProblem                problem;
    std::unique_ptr<Amesos_BaseSolver>  solver;
  };
#endif
}

#include <deal.II/base/mpi.h>
#include <deal.II/base/index_set.h>

#include <memory>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>
//#include <deal.II/grid/tria_boundary_lib.h>
#include <deal.II/grid/manifold_lib.h>

#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_in.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/affine_constraints.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/matrix_tools.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/solution_transfer.h>


// C++
#include <fstream>
#include <sstream>

// At the end of this top-matter, we import
// all deal.II names into the global
// namespace:				
using namespace dealii;



// First, we define tensors for the solution variables
// v (velocity), u (displacement), p (pressure),
// and w (second displacment). Moreover, we define 
// corresponding tensors for derivatives (e.g., gradients, 
// deformation gradients) and
// linearized tensors that are needed to solve the 
// non-linear problem with Newton's method.   
namespace ALE_Transformations
{    
  template <int dim> 
    inline
    Tensor<2,dim> 
    get_pI (unsigned int q,
	    std::vector<Vector<double> > &old_solution_values)
    {
      Tensor<2,dim> tmp;
      tmp[0][0] =  old_solution_values[q](dim+dim);
      tmp[1][1] =  old_solution_values[q](dim+dim);
      tmp[2][2] =  old_solution_values[q](dim+dim);
          
      return tmp;
    }

  template <int dim> 
    inline
    Tensor<2,dim> 
    get_pI_LinP (const double &phi_i_p)
    {
      Tensor<2,dim> tmp;
      tmp[0][0] = phi_i_p;    
      tmp[1][1] = phi_i_p;
      tmp[2][2] = phi_i_p; 
      
      return tmp;
    }

 template <int dim> 
  inline
  Tensor<1,dim> 
  get_grad_p (unsigned int q,
	      std::vector<std::vector<Tensor<1,dim> > > &old_solution_grads)	 
    {      
      Tensor<1,dim> grad_p;
      grad_p[0] =  old_solution_grads[q][dim+dim][0];
      grad_p[1] =  old_solution_grads[q][dim+dim][1];
      grad_p[2] =  old_solution_grads[q][dim+dim][2];
            
      return grad_p;
   }

 template <int dim> 
   inline
   Tensor<1,dim> 
   get_grad_p_LinP (const Tensor<1,dim> &phi_i_grad_p)	 
   {
     Tensor<1,dim> grad_p;      
     grad_p[0] =  phi_i_grad_p[0];
     grad_p[1] =  phi_i_grad_p[1];
     grad_p[2] =  phi_i_grad_p[2];
	   
     return grad_p;
   }

 template <int dim> 
   inline
   Tensor<2,dim> 
   get_grad_v (unsigned int q,
	       std::vector<std::vector<Tensor<1,dim> > > &old_solution_grads)	 
   {           
     Tensor<2,dim> grad_v;     
     grad_v[0][0] =  old_solution_grads[q][0][0];
     grad_v[0][1] =  old_solution_grads[q][0][1];
     grad_v[0][2] =  old_solution_grads[q][0][2];

     grad_v[1][0] =  old_solution_grads[q][1][0];
     grad_v[1][1] =  old_solution_grads[q][1][1];
     grad_v[1][2] =  old_solution_grads[q][1][2];

     grad_v[2][0] =  old_solution_grads[q][2][0];
     grad_v[2][1] =  old_solution_grads[q][2][1];
     grad_v[2][2] =  old_solution_grads[q][2][2];
      
     return grad_v;
   }

 template <int dim> 
   inline
   Tensor<2,dim> 
   get_grad_v_T (const Tensor<2,dim> &tensor_grad_v)
   {     
     Tensor<2,dim> grad_v_T;
     grad_v_T = transpose (tensor_grad_v);
	          
     return grad_v_T;
   }

 template <int dim> 
   inline
   Tensor<2,dim> 
   get_grad_u (unsigned int q,
	       std::vector<std::vector<Tensor<1,dim> > > &old_solution_grads)	 
   {           
     Tensor<2,dim> grad_u;     
     grad_u[0][0] =  old_solution_grads[q][dim][0];
     grad_u[0][1] =  old_solution_grads[q][dim][1];
     grad_u[0][2] =  old_solution_grads[q][dim][2];
	  
     grad_u[1][0] =  old_solution_grads[q][dim+1][0];
     grad_u[1][1] =  old_solution_grads[q][dim+1][1];
     grad_u[1][2] =  old_solution_grads[q][dim+1][2];
	  
     grad_u[2][0] =  old_solution_grads[q][dim+2][0];
     grad_u[2][1] =  old_solution_grads[q][dim+2][1];
     grad_u[2][2] =  old_solution_grads[q][dim+2][2];
      
     return grad_u;
   }

 template <int dim> 
   inline
   Tensor<2,dim> 
   get_grad_w (unsigned int q,
	       const std::vector<std::vector<Tensor<1,dim> > > &old_solution_grads)	 
   {   
     Tensor<2,dim> grad_w;     
     for (unsigned int i=0; i<dim; ++i)
       for (unsigned int j=0; j<dim; ++j)
	 grad_w[i][j] = old_solution_grads[q][dim+dim+1+i][j];

     return grad_w;
   }

 template <int dim> 
   inline
   Tensor<1,dim> 
   get_w (unsigned int q,
	  const std::vector<Vector<double> > &old_solution_values)
   {
     Tensor<1,dim> w;     
     for (unsigned int i=0; i<dim; ++i)
       w[i] = old_solution_values[q](dim+dim+1+i);
     
     return w;          
   }



 template <int dim> 
   inline
   Tensor<2,dim> 
   get_grad_v_LinV (const Tensor<2,dim> &phi_i_grads_v)	 
   {     
     Tensor<2,dim> tmp;		 
     tmp[0][0] = phi_i_grads_v[0][0];
     tmp[0][1] = phi_i_grads_v[0][1];
     tmp[0][2] = phi_i_grads_v[0][2];

     tmp[1][0] = phi_i_grads_v[1][0];
     tmp[1][1] = phi_i_grads_v[1][1];
     tmp[1][2] = phi_i_grads_v[1][2];
     
     tmp[2][0] = phi_i_grads_v[2][0];
     tmp[2][1] = phi_i_grads_v[2][1];
     tmp[2][2] = phi_i_grads_v[2][2];
        
     return tmp;
   }
	       
 template <int dim> 
   inline
   Tensor<2,dim> 
   get_Identity ()
   {     
     Tensor<2,dim> identity;
     identity[0][0] = 1.0;
     identity[1][1] = 1.0; 
     identity[2][2] = 1.0; 
      
     return identity;
   }

 template <int dim> 
   inline
   Tensor<2,dim> 
   get_F (unsigned int q,
	  std::vector<std::vector<Tensor<1,dim> > > &old_solution_grads)
   {     
     Tensor<2,dim> F;
     F[0][0] = 1.0 +  old_solution_grads[q][dim][0];
     F[0][1] =        old_solution_grads[q][dim][1];
     F[0][2] =        old_solution_grads[q][dim][2];

     F[1][0] =       old_solution_grads[q][dim+1][0];
     F[1][1] = 1.0 + old_solution_grads[q][dim+1][1];
     F[1][2] =       old_solution_grads[q][dim+1][2];

     F[2][0] =       old_solution_grads[q][dim+2][0];
     F[2][1] =       old_solution_grads[q][dim+2][1];
     F[2][2] = 1.0 + old_solution_grads[q][dim+2][2];
     
     return F;
   }

 template <int dim> 
 inline
 Tensor<2,dim> 
 get_F_T (const Tensor<2,dim> &F)
    {
      return  transpose (F);
    }

 template <int dim> 
 inline
 Tensor<2,dim> 
 get_F_Inverse (const Tensor<2,dim> &F)
    {     
      return invert (F);    
    }

 template <int dim> 
 inline
 Tensor<2,dim> 
 get_F_Inverse_T (const Tensor<2,dim> &F_Inverse)
   { 
     return transpose (F_Inverse);
   }

 template <int dim> 
 inline
 double
 get_J (const Tensor<2,dim> &tensor_F)
   {     
     return determinant (tensor_F);
   }

 template <int dim> 
 inline
 Tensor<1,dim> 
 get_v (unsigned int q,
	std::vector<Vector<double> > &old_solution_values)
   {
     Tensor<1,dim> v;
     v[0] = old_solution_values[q](0);
     v[1] = old_solution_values[q](1);
     v[2] = old_solution_values[q](2);
     
     return v;
   }

 template <int dim> 
   inline
   Tensor<1,dim> 
   get_v_LinV (const Tensor<1,dim> &phi_i_v)
   {
     Tensor<1,dim> tmp;     
     tmp[0] = phi_i_v[0];
     tmp[1] = phi_i_v[1];
     tmp[2] = phi_i_v[2];
     
     return tmp;    
   }

 template <int dim> 
   inline
   Tensor<1,dim> 
   get_u (unsigned int q,
	  std::vector<Vector<double> > &old_solution_values)
   {
     Tensor<1,dim> u;     
     u[0] = old_solution_values[q](dim);
     u[1] = old_solution_values[q](dim+1);
     u[2] = old_solution_values[q](dim+2);
     
     return u;
   }

 template <int dim> 
   inline
   Tensor<1,dim> 
   get_u_LinU (const Tensor<1,dim> &phi_i_u)
   {
     Tensor<1,dim> tmp;     
     tmp[0] = phi_i_u[0];
     tmp[1] = phi_i_u[1];
     tmp[2] = phi_i_u[2];

     return tmp;    
   }
 


 template <int dim> 
   inline
   double
   get_J_Inverse_LinU (const double &J,
			const double &J_LinU)
    {

    
      return (-1.0/std::pow(J,2) * J_LinU);
    }

template <int dim> 
 inline
 Tensor<2,dim>
  get_F_LinU (const Tensor<2,dim> &phi_i_grads_u)  
  {
    Tensor<2,dim> tmp;
    tmp[0][0] = phi_i_grads_u[0][0];
    tmp[0][1] = phi_i_grads_u[0][1];
    tmp[0][2] = phi_i_grads_u[0][2];

    tmp[1][0] = phi_i_grads_u[1][0];
    tmp[1][1] = phi_i_grads_u[1][1];
    tmp[1][2] = phi_i_grads_u[1][2];

    tmp[2][0] = phi_i_grads_u[2][0];
    tmp[2][1] = phi_i_grads_u[2][1];
    tmp[2][2] = phi_i_grads_u[2][2];
        
    return tmp;
  }
 
}


/////////////////////////////////////////////////////////////


namespace NSE_in_ALE
{
template <int dim> 
inline
double
get_divergence_u_LinU (const Tensor<2,dim> phi_i_grads_u)
{
  return (phi_i_grads_u[0][0] + phi_i_grads_u[1][1] + phi_i_grads_u[2][2]);
}



 // get_sigma_ALE
 template <int dim> 
 inline
 Tensor<2,dim>
 get_stress_fluid_ALE (const double &density,
		const double &viscosity,	
		const Tensor<2,dim> &pI,
		const Tensor<2,dim> &grad_v,
		const Tensor<2,dim> &grad_v_T,
		const Tensor<2,dim> &F_Inverse,
		const Tensor<2,dim> &F_Inverse_T)
    {
      Tensor<2,dim> tmp;
       tmp = (-pI + density * viscosity *
			   (grad_v * F_Inverse + 			    
			    F_Inverse_T * grad_v_T ));

       return tmp;

   }


 // get_sigma_ALE
 template <int dim> 
 inline
 Tensor<2,dim>
 get_stress_fluid_except_pressure_ALE (const double &density,
		const double &viscosity,	
		const Tensor<2,dim> &grad_v,
		const Tensor<2,dim> &grad_v_T,
		const Tensor<2,dim> &F_Inverse,
		const Tensor<2,dim> &F_Inverse_T)
    {
      Tensor<2,dim> tmp;
       tmp = (density * viscosity *
			   (grad_v * F_Inverse + 			 
			    F_Inverse_T * grad_v_T ));

       return tmp;

   }


 // get_J_pI_F_InverseT_LinAll
 template <int dim> 
   inline
   Tensor<2,dim> 
   get_stress_fluid_ALE_1st_term_LinAll (const Tensor<2,dim> &pI,
					       const Tensor<2,dim> &F_Inverse_T,
					       const Tensor<2,dim> &J_F_Inverse_T_LinU,					     
					       const Tensor<2,dim> &pI_LinP,
					       const double &J)
    {          
      //   (J * sigma_ALE * F_Inverse_T , phi_i_grads_v )
      return (-J * pI_LinP * F_Inverse_T - pI * J_F_Inverse_T_LinU);	    	     
    }

template <int dim> 
 inline
 Tensor<2,dim> 
  get_stress_fluid_ALE_2nd_term_LinAll_short (const Tensor<2,dim> J_F_Inverse_T_LinU,					    
					      const Tensor<2,dim> stress_fluid_ALE,
					      const Tensor<2,dim> grad_v,
					      const Tensor<2,dim> grad_v_LinV,					    
					      const Tensor<2,dim> F_Inverse,
					      const Tensor<2,dim> F_Inverse_LinU,					    
					      const double J,
					      const double &viscosity,
					      const double &density 
					      )  
{
    Tensor<2,dim> sigma_LinV;
    Tensor<2,dim> sigma_LinU;

    sigma_LinV = grad_v_LinV * F_Inverse + transpose(F_Inverse) * transpose(grad_v_LinV);
    sigma_LinU = grad_v *  F_Inverse_LinU + transpose(F_Inverse_LinU) * transpose(grad_v);
 
    return (density * viscosity * 
	    (sigma_LinV + sigma_LinU) * J * transpose(F_Inverse) +
	    stress_fluid_ALE * J_F_Inverse_T_LinU);
    

  }

// new
template <int dim> 
 inline
 Tensor<2,dim> 
  get_stress_fluid_ALE_3rd_term_LinAll_short (const Tensor<2,dim> F_Inverse,			   
					      const Tensor<2,dim> F_Inverse_LinU,					     
					      const Tensor<2,dim> grad_v,
					      const Tensor<2,dim> grad_v_LinV,					    
					      const double &viscosity,
					      const double &density,
					      const double J,
					      const Tensor<2,dim> J_F_Inverse_T_LinU)		    		  			     
{
  return density * viscosity * 
    ( J_F_Inverse_T_LinU * transpose(grad_v) * transpose(F_Inverse) +
     J * transpose(F_Inverse) * transpose(grad_v_LinV) * transpose(F_Inverse) +
      J * transpose(F_Inverse) * transpose(grad_v) * transpose(F_Inverse_LinU));

}




template <int dim> 
 inline
 Tensor<1,dim> 
get_Convection_LinAll_short (const Tensor<2,dim> &phi_i_grads_v,
			     const Tensor<1,dim> &phi_i_v,
			     const double &J,
			     const double &J_LinU,
			     const Tensor<2,dim> &F_Inverse,
			     const Tensor<2,dim> &F_Inverse_LinU,			    			
			     const Tensor<1,dim> &v,
			     const Tensor<2,dim> &grad_v,				
			     const double &density	   			     
			     )
{
  // Linearization of fluid convection term
  // rho J(F^{-1}v\cdot\grad)v = rho J grad(v)F^{-1}v

  Tensor<1,dim> convection_LinU;
  convection_LinU = (J_LinU * grad_v * F_Inverse * v +
		      J * grad_v * F_Inverse_LinU * v);

  Tensor<1,dim> convection_LinV;
  convection_LinV = (J * (phi_i_grads_v * F_Inverse * v + 
			   grad_v * F_Inverse * phi_i_v));

  return density * (convection_LinU + convection_LinV);
}


template <int dim> 
 inline
 Tensor<1,dim> 
get_Convection_u_LinAll_short (const Tensor<2,dim> &phi_i_grads_v,
			       const Tensor<1,dim> &phi_i_u,
			       const double &J,
			       const double &J_LinU,			    
			       const Tensor<2,dim> &F_Inverse,
			       const Tensor<2,dim> &F_Inverse_LinU,
			       const Tensor<1,dim> &u,
			       const Tensor<2,dim> &grad_v,				
			       const double &density	   			     
			       )
{
  // Linearization of fluid convection term
  // rho J(F^{-1}v\cdot\grad)u = rho J grad(v)F^{-1}u

  Tensor<1,dim> convection_LinU;
  convection_LinU = (J_LinU * grad_v * F_Inverse * u +
		      J * grad_v * F_Inverse_LinU * u +
		      J * grad_v * F_Inverse * phi_i_u);

  Tensor<1,dim> convection_LinV;
  convection_LinV = (J * phi_i_grads_v * F_Inverse * u); 
			  

  return density * (convection_LinU + convection_LinV);
}



template <int dim> 
 inline
 Tensor<1,dim> 
get_Convection_u_old_LinAll_short (const Tensor<2,dim> &phi_i_grads_v,				 
				   const double &J,
				   const double &J_LinU,				 
				   const Tensor<2,dim> &F_Inverse,
				   const Tensor<2,dim> &F_Inverse_LinU,				 			
				   const Tensor<1,dim> &old_timestep_solution_displacement,	
				   const Tensor<2,dim> &grad_v,				
				   const double &density					     		       	     
				   )
{
  // Linearization of fluid convection term
  // rho J(F^{-1}v\cdot\grad)u = rho J grad(v)F^{-1}u

  Tensor<1,dim> convection_LinU;
  convection_LinU = (J_LinU * grad_v * F_Inverse * old_timestep_solution_displacement +
		      J * grad_v * F_Inverse_LinU * old_timestep_solution_displacement);
		    
  Tensor<1,dim> convection_LinV;
  convection_LinV = (J * phi_i_grads_v * F_Inverse * old_timestep_solution_displacement); 
			  

  return density * (convection_LinU  + convection_LinV);
}


template <int dim> 
 inline
Tensor<1,dim> get_accelaration_term_LinAll (const Tensor<1,dim> &phi_i_v,
					    const Tensor<1,dim> v,
					    const Tensor<1,dim> old_timestep_v,
					    const double &J_LinU,
					    const double &J,
					    const double old_timestep_J,
					    const double &density_fluid)
{   
  //FSI
  return density_fluid/2.0 * (J_LinU * (v - old_timestep_v) + (J + old_timestep_J) * phi_i_v);
			         				      
}


}

/// <>








namespace Structure_Terms_in_ALE
{
  // Green-Lagrange strain tensor
  template <int dim> 
 inline
 Tensor<2,dim> 
 get_E (const Tensor<2,dim> &F_T,
	const Tensor<2,dim> &F,
	const Tensor<2,dim> &Identity)
    {
     
      return 0.5 * (F_T * F - Identity);
    }

  template <int dim> 
    inline
    double
    get_tr_E (const Tensor<2,dim> &E)
    {     
      return trace (E);
    }
   
}



// In this class, we define a function
// that deals with the boundary values.
// For our configuration, 
// we impose of parabolic inflow profile for the
// velocity at the left hand side of the channel. We choose
// a time dependent inflow profile with smooth 
// increase, to avoid difficulties at the beginning
// of the computation.			
template <int dim>
class BoundaryParabola : public Function<dim> 
{
  public:
  BoundaryParabola (const double time, std::string test_case)    
    : Function<dim>(dim+dim+dim+1) 
    {
      _time = time;
      _test_case = test_case;
    }
    
  virtual double value (const Point<dim>   &p,
			const unsigned int  component = 0) const;

  virtual void vector_value (const Point<dim> &p, 
			     Vector<double>   &value) const;

private:
  double _time;
  std::string _test_case;

};

// The boundary values are given to component 
// with number 0.
template <int dim>
double
BoundaryParabola<dim>::value (const Point<dim>  &p,
			     const unsigned int component) const
{
  Assert (component < this->n_components,
	  ExcIndexRange (component, 0, this->n_components));

  const long double pi = 3.141592653589793238462643;
  
  // The maximum inflow depends on the configuration
  // for the different test cases:
  // FSI 1: 0.2; FSI 2: 1.0; FSI 3: 2.0
  //
  // For the two unsteady test cases FSI 2 and FSI 3, it
  // is recommanded to start with a smooth increase of 
  // the inflow. Hence, we use the cosine function 
  // to control the inflow at the beginning until
  // the total time 2.0 has been reached. 
  
  // 2.25 from my previous computations
  // Lukas: 1.75				
  // FSI 1: 0.2; FSI 2: 1.0; FSI 3: 1.75
  double inflow_velocity = 0.0;
  if (_test_case == "FSI1")
    inflow_velocity = 0.2;
  else if (_test_case == "FSI2")
    inflow_velocity = 1.0;
  else if (_test_case == "FSI3")
    inflow_velocity = 1.75;


  const double H = 0.41;

  if (component == 0)  
	{ 
	  if (_time < 1.0)
	    {
	      return   (inflow_velocity * 
			(36 * p(1) * (H - p(1)) * 
			 p(2) * (H - p(2)))/(H*H*H*H)
			* (0.5 - 0.5 * std::cos(pi * _time))
			//inflow_velocity * 16.0 * p(1) * p(2) *
			//(1.0 - std::cos(pi/2.0 * _time))/2.0 * 
			//(H-p(1))*(H-p(2))/(H*H*H*H)
			//* std::sin(pi*_time/8.0)
			);
	    }
	  else 
	    {
	      return   (inflow_velocity * 
			(36 * p(1) * (H - p(1)) * 
			 p(2) * (H - p(2)))/(H*H*H*H)
			//inflow_velocity * 16.0 * p(1) * p(2) *
			//(H-p(1))*(H-p(2))/(H*H*H*H)
			//* std::sin(pi*_time/8.0)
			);
	    }
	}
 
  return 0;
}



template <int dim>
void
BoundaryParabola<dim>::vector_value (const Point<dim> &p,
				    Vector<double>   &values) const 
{
  for (unsigned int c=0; c<this->n_components; ++c)
    values (c) = BoundaryParabola<dim>::value (p, c);
}


// In the next class, we define the main problem at hand.
// Here, we implement
// the top-level logic of solving a
// time dependent FSI problem in a 
// monolithic ALE framework.
//
// The initial framework of our programme is based on the 
// step-22 tutorial program, which 
// explains best how to deal with vector-valued problems in
// deal.II. However, we extend that programme by several additional elements:
// i)   additional non-linearity in the fluid (convection term)
//      -> requires non-linear solution algorithm
// ii)  non-linear structure problem that is fully coupled to the fluid
//      -> second source of non-linearities due to the transformation
// iii) implementation of a Newton-like method to solve the non-linear problem  
//
// To construct the ALE mapping for the fluid mesh motion, we 
// solve an additional partial differential equation that 
// is given by the biharmonic equation. This kind of equation
// will be split into two equations (Lit. Ciarlet), 
// to avoid H^2 conforming finite elements.
//
// All equations are written in a common global system that 
// is referred to as a monolithic solution algorithm.
// 
// The discretization of the continuous problem is organized
// as follows: 
// - time discretization is based on finite differences 
// - spatial discretization is based on a Galerkin finite element scheme
// - the non-linear problem is solved by a Newton-like method 
//
// The  program is organized as follows. First, we set up
// runtime parameters and the system as done in other deal.II tutorial steps. 
// Then, we assemble
// the system matrix (Jacobian of Newton's method) 
// and system right hand side (residual of Newton's method) for the non-linear
// system. Two functions for the boundary values are provided because
// we are only supposed to apply boundary values in the first Newton step. In the
// subsequent Newton steps all Dirichlet values have to be equal zero.
// Afterwards, the routines for solving the linear 
// system and the Newton iteration are self-explaining. The following
// function is standard in deal.II tutorial steps:
// writing the solutions to graphical output. 
// The last three functions provide the framework to compute 
// functional values of interest. For the given fluid-structure
// interaction problem, we compute the displacement in the x- and y-directions 
// of the structure at a certain point. We are also interested in the observation
// of the drag- and lift evaluations, which are achieved by line-integration over faces.    
template <int dim>
class FSI_ALE_Problem 
{
public:
  
  FSI_ALE_Problem (const unsigned int degree);
  ~FSI_ALE_Problem (); 
  void run ();
  
private:
 
  void set_runtime_parameters ();

  // Create system matrix, rhs and distribute degrees of freedom.
  void setup_system ();

  // Removes the displacement test functions on the interface from
  // the fluid mesh motion equation
  void make_fluid_test_constraints ();

  // Assemble left and right hand side for Newton's method
  void assemble_system_matrix ();   
  void assemble_system_rhs ();

  // Boundary conditions (bc)
  void set_bc_in_initial_newton_guess (const double time);
  void set_bc_in_subsequent_newton_iter ();

  // Linear solver
  void solve ();

  // Nonlinear solver
  void newton_iteration(const double time);			  

  // Graphical visualization of output
  void output_results (const unsigned int refinement_cycle,
		       const BlockVector<double> solution) const;


  // Evaluation of functional values  
  void compute_functional_values ();

  double compute_point_value (Point<dim> p,
			      const unsigned int component) const;
  
  void compute_drag_lift_fsi_fluid_tensor ();
  void compute_drag_lift_fluid_residual ();

  void compute_minimal_J();

  // Local mesh refinement
  void refine_mesh();

  const unsigned int   degree;
  
  Triangulation<dim>   triangulation;
  FESystem<dim>        fe;
  DoFHandler<dim>      dof_handler;

  //ConstraintMatrix     constraints;
  AffineConstraints<double> constraints;

  // Row (test function) constraints for the fluid cells: identical to
  // 'constraints', but in addition the displacement test functions
  // living on the fluid-structure interface are set to zero.
  // See make_fluid_test_constraints().
  AffineConstraints<double> constraints_fluid_test;
  

  // The matrix is distributed row-wise among the MPI processes and
  // is factorized with MUMPS (via PETSc or Trilinos). The mesh and all vectors 
  // are stored completely on each process.
  const MPI_Comm     mpi_communicator;
  const unsigned int this_mpi_process;
  IndexSet           locally_owned_dofs;
  LA::MPI::SparseMatrix system_matrix;
  
  BlockVector<double> solution, newton_update, old_timestep_solution;
  BlockVector<double> system_rhs;
  
  TimerOutput         timer;
  
  // Global variables for timestepping scheme   
  unsigned int timestep_number;
  unsigned int max_no_timesteps;  
  double timestep, theta, time; 
  std::string time_stepping_scheme;

  // Fluid parameters 
  double density_fluid, viscosity; 
  
  // Structure parameters
  double density_structure; 
  double lame_coefficient_mu, lame_coefficient_lambda, poisson_ratio_nu;  

  // Other parameters to control the fluid mesh motion 
  double cell_diameter;  
  double alpha_u, alpha_w;

  double force_structure_x, force_structure_y, force_structure_z;
  
  std::string test_case;

  SolverControl direct_solver_control;
  std::unique_ptr<LA::DirectSolver> A_direct;
  
  

};


// The constructor of this class is comparable 
// to other tutorials steps, e.g., step-22, and step-31. 
// We are going to use the following finite element discretization: 
// Q_2^c for the fluid, Q_2^c for the structure, P_1^dc for the pressure, 
// and Q_2^c for the additional displacement. 
template <int dim>
FSI_ALE_Problem<dim>::FSI_ALE_Problem (const unsigned int degree)
                :
                degree (degree),
		//triangulation (Triangulation<dim>::maximum_smoothing),
		triangulation (Triangulation<dim>::none),
                fe (FE_Q<dim>(degree+1), dim,                    
		    FE_Q<dim>(degree+1), dim,		    
		    FE_DGP<dim>(degree), 1,
		    // additional displacement w
		    FE_Q<dim>(degree+1), dim),
                dof_handler (triangulation),
		mpi_communicator (MPI_COMM_WORLD),
		this_mpi_process (Utilities::MPI::this_mpi_process (mpi_communicator)),
		timer (std::cout, TimerOutput::summary, TimerOutput::wall_times)
{
  test_case = "FSI2";
}


// This is the standard destructor.
template <int dim>
FSI_ALE_Problem<dim>::~FSI_ALE_Problem () 
{
}




template <int dim>
void FSI_ALE_Problem<dim>::set_runtime_parameters ()
{
   // Fluid parameters
  density_fluid = 1.0e+3;
  viscosity     = 1.0e-3; 


  // Structure parameters
  // FSI 1 & 3: 1.0e+3; FSI 2: 1.0e+4
  if (test_case == "FSI1" || test_case == "FSI3")
    density_structure = 1.0e+3; 
  else 
    density_structure = 1.0e+4; 


  // FSI 1 & 2: 0.5e+6; FSI 3: 2.0e+6
  if (test_case == "FSI1" || test_case == "FSI2")
    lame_coefficient_mu  = 0.5e+5; 
  else 
    lame_coefficient_mu  = 2.0e+6;

  poisson_ratio_nu = 0.4; 
  
  lame_coefficient_lambda =  (2 * poisson_ratio_nu * lame_coefficient_mu)/
    (1.0 - 2 * poisson_ratio_nu);
  
  // Force on beam
  force_structure_x = 0.0;
  force_structure_y = 0.0;
  force_structure_z = 0.0;


  // Parameters of the biharmonic fluid mesh motion equations
  // Without back coupling to the solid (see make_fluid_test_constraints()), both 
  // parameters only scale their equations, i.e., the solution 
  // does not depend on them. Very small values yield badly 
  // scaled linear systems.
  alpha_u = 1.0;
  alpha_w = 1.0;
  
  // Timestepping schemes
  //BE, CN, CN_shifted
  if (test_case == "FSI1")
    time_stepping_scheme = "BE";
  else 
    time_stepping_scheme = "CN_shifted";

  // Timestep size:
  // FSI-3d 1: 1.0 (quasi-stationary)
  // FSI-3d 2: <= 1.0e-2 (non-stationary)
  // FSI-3d 3: <= 1.0e-3 (non-stationary)
  if (test_case == "FSI1")
    timestep = 1.0;
  else if (test_case == "FSI2")
    timestep = 1.0e-2;
  else if (test_case == "FSI3")
    timestep = 1.0e-3;

  // Maximum number of timesteps:
  // FSI 1: 15 , T= 15   (timestep == 1.0)
  // FSI 2: 1500, T= 15  (timestep == 1.0e-2)
  // FSI 3: 10000, T= 10 (timestep == 1.0e-3)
  if (test_case == "FSI1")
    max_no_timesteps = 15;
  else if (test_case == "FSI2")
    max_no_timesteps = 1000;
  else if (test_case == "FSI3")
    max_no_timesteps = 8000;
  
  // A variable to count the number of time steps
  timestep_number = 0;

  // Counts total time  
  time = 0;
 
  // Here, we choose a time-stepping scheme that
  // is based on finite differences:
  // BE         = backward Euler scheme 
  // CN         = Crank-Nicolson scheme
  // CN_shifted = time-shifted Crank-Nicolson scheme 
  // For further properties of these schemes,
  // we refer to standard literature.
  if (time_stepping_scheme == "BE")
    theta = 1.0;
  else if (time_stepping_scheme == "CN")
    theta = 0.5;
  else if (time_stepping_scheme == "CN_shifted")
    {
      // INFO: when timestep 'large' use 1e-2 * timestep for instance
      theta = 0.5 + timestep;
    }
  else 
    std::cout << "No such timestepping scheme" << std::endl;

  // In the following, we read a *.inp grid from a file.
  // The geometry information is based on the 
  // fluid-structure interaction benchmark problems 
  // (Lit. J. Hron, S. Turek, 2006)
  std::string grid_name;

  // Nov 2019: FSI 3d benchmark; grid from Lukas
  grid_name = "fsi-3d_bench2.inp";
  
  GridIn<dim> grid_in;
  grid_in.attach_triangulation (triangulation);
  std::ifstream input_file(grid_name.c_str());      
  Assert (dim==3, ExcInternalError());
  grid_in.read_ucd (input_file); 
  
  // TODO: use manifold
//  Point<dim> p(0.2, 0.2);
//  double radius = 0.05;
//  static const HyperBallBoundary<dim> boundary(p,radius);
//  triangulation.set_boundary (80, boundary);
//  triangulation.set_boundary (81, boundary);



  // Align circle_boundary and flag_circle_boundary with (exact) circle
  Point<dim> p{0.5, 0.2, 0.0};

  Tensor<1, dim> direction;
  direction[2] = 1;

  auto boundary = new dealii::CylindricalManifold<dim>(direction, p);
  
  for (auto &face : triangulation.active_face_iterators())
    if (face->at_boundary() && 
	(face->boundary_id() == 80 || face->boundary_id() == 81))
      face->set_all_manifold_ids(80);
  
  triangulation.set_manifold(80, *boundary);
 

  triangulation.refine_global (0); 
 
}



// This function is similar to many deal.II tuturial steps.
template <int dim>
void FSI_ALE_Problem<dim>::setup_system ()
{
  //timer.enter_section("Setup system.");
  TimerOutput::Scope t(timer, "setup");

  
  // The factorization refers to the old matrix and must be deleted first
  A_direct.reset ();
  system_matrix.clear ();
  
  // Each process assembles the cells of its own subdomain only
  GridTools::partition_triangulation_zorder 
    (Utilities::MPI::n_mpi_processes (mpi_communicator), triangulation);

  dof_handler.distribute_dofs (fe);  
  DoFRenumbering::Cuthill_McKee (dof_handler);

  // We are dealing with 10 components for this 
  // three-dimensional fluid-structure interacion problem
  // Precisely, we use:
  // velocity in x, y and z:                 0
  // structure displacement in x, y and z:   1
  // scalar pressure field:                  2
  // additional displacement in x, y and z:  3
  std::vector<unsigned int> block_component (dim+dim+dim+1,0);
  block_component[dim]     = 1;
  block_component[dim+1]   = 1;
  block_component[dim+2]   = 1;
  block_component[dim+dim] = 2;
  for (unsigned int c=dim+dim+1; c<dim+dim+dim+1; ++c)
    block_component[c] = 3;
 
  DoFRenumbering::component_wise (dof_handler, block_component);

  {				 
    constraints.clear ();
    set_bc_in_subsequent_newton_iter ();
    DoFTools::make_hanging_node_constraints (dof_handler,
					     constraints);
  }
  constraints.close ();

  make_fluid_test_constraints ();
  
  std::vector<types::global_dof_index> dofs_per_block (4);
  //DoFTools::count_dofs_per_block (dof_handler, dofs_per_block, block_component);
  dofs_per_block = DoFTools::count_dofs_per_fe_block (dof_handler, block_component);  
  const unsigned int n_v = dofs_per_block[0],
    n_u = dofs_per_block[1],
    n_p =  dofs_per_block[2],
    n_w =  dofs_per_block[3];

  std::cout << "Cells:\t"
            << triangulation.n_active_cells()
            << std::endl  	  
            << "DoFs:\t"
            << dof_handler.n_dofs()
            << " (" << n_v << '+' << n_u << '+' << n_p << '+' << n_w <<  ')'
            << std::endl;

  // Rows owned by this process: contiguous ranges, as required by PETSc
  // (one process: all rows). 
  // Rows of other processes are ignored by the sparsity pattern.
  locally_owned_dofs 
    = Utilities::MPI::create_evenly_distributed_partitioning 
    (mpi_communicator, dof_handler.n_dofs());
  {
    DynamicSparsityPattern dsp (dof_handler.n_dofs(), dof_handler.n_dofs(), 
				locally_owned_dofs);

    // Couplings between the components. In the equations for u and w, the 
    // space directions are decoupled, and w does neither enter the 
    // momentum equations nor the incompressibility. This 
    // saves a lot of fill-in in the direct solver.
    Table<2,DoFTools::Coupling> coupling (dim+dim+dim+1, dim+dim+dim+1);
    for (unsigned int i=0; i<dim+dim+dim+1; ++i)
      for (unsigned int j=0; j<dim+dim+dim+1; ++j)
	{
	  const bool flow_test    = (i < dim || i == dim+dim);
	  const bool flow_trial   = (j < dim+dim+1);
	  // direction of a component of v, u or w
	  const unsigned int dir_i = (i < dim+dim) ? i % dim : (i - (dim+dim+1)) % dim;
	  const unsigned int dir_j = (j < dim+dim) ? j % dim : (j - (dim+dim+1)) % dim;
	  const bool couple = flow_test ? flow_trial : (j != dim+dim && dir_i == dir_j);
	  coupling[i][j] = couple ? DoFTools::always : DoFTools::none;
	}

    DoFTools::make_sparsity_pattern (dof_handler, coupling, dsp, constraints, false);
    system_matrix.reinit (locally_owned_dofs, locally_owned_dofs, dsp, 
			  mpi_communicator);
  }

  // Actual solution at time step n
  solution.reinit (4);
  solution.block(0).reinit (n_v);
  solution.block(1).reinit (n_u);
  solution.block(2).reinit (n_p);
  solution.block(3).reinit (n_w);
 
  solution.collect_sizes ();
 
  // Old timestep solution at time step n-1
  old_timestep_solution.reinit (4);
  old_timestep_solution.block(0).reinit (n_v);
  old_timestep_solution.block(1).reinit (n_u);
  old_timestep_solution.block(2).reinit (n_p);
  old_timestep_solution.block(3).reinit (n_w);
 
  old_timestep_solution.collect_sizes ();


  // Updates for Newton's method
  newton_update.reinit (4);
  newton_update.block(0).reinit (n_v);
  newton_update.block(1).reinit (n_u);
  newton_update.block(2).reinit (n_p);
  newton_update.block(3).reinit (n_w);
 
  newton_update.collect_sizes ();
 
  // Residual for  Newton's method
  system_rhs.reinit (4);
  system_rhs.block(0).reinit (n_v);
  system_rhs.block(1).reinit (n_u);
  system_rhs.block(2).reinit (n_p);
  system_rhs.block(3).reinit (n_w);

  system_rhs.collect_sizes ();

  //timer.exit_section(); 
}


// The biharmonic mesh motion model is posed in the fluid domain only and
// takes the solid displacement as Dirichlet datum on the interface:
//
//    alpha_u (grad w, grad phi^u)_{Omega_f} = 0   for all phi^u
//    with phi^u = 0 on Gamma_i,
//    alpha_w ((w, phi^w) - (grad u, grad phi^w))_{Omega_f and Omega_s} = 0.
//
// Since u is one global H^1 function, the test functions of the interface 
// nodes have support in both sub-domains. If they are kept in the fluid cells, 
// the mesh motion equation acts as an artificial traction on the relation 
// d_t u_s = v_s, i.e., we have a non-physical back coupling from the
// fluid mesh to the solid, which is only small as long as alpha_u is small. 
//
// We therefore build a second constraints object, which is exclusively used for 
// the ROWS (test functions) of the fluid cells. The COLUMNS (trial 
// functions) are not touched: u_f = u_s on the interface still 
// enters the mesh motion equation as data.
// Going over the global dofs (rather than over the faces of a cell) also 
// treats the fluid cells that touch the interface in one single vertex only.
//
// The test functions phi^w of the second equation MUST be kept on the interface. 
// Together with the solid cells, they prescribe the second boundary 
// condition of the biharmonic equation in a weak sense: d_n u_f = d_n u_s. 
// This is no back coupling, because w does not enter any equation of the solid.
template <int dim>
void FSI_ALE_Problem<dim>::make_fluid_test_constraints ()
{
  std::vector<bool> dof_touches_fluid (dof_handler.n_dofs(), false);
  std::vector<bool> dof_touches_solid (dof_handler.n_dofs(), false);
  std::vector<bool> dof_is_displacement (dof_handler.n_dofs(), false);

  std::vector<types::global_dof_index> local_dof_indices (fe.dofs_per_cell);
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      cell->get_dof_indices (local_dof_indices);
      for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
	{
	  const unsigned int comp_i = fe.system_to_component_index(i).first; 
	  if (comp_i >= dim && comp_i < dim+dim)
	    dof_is_displacement[local_dof_indices[i]] = true;

	  if (cell->material_id() == 2)
	    dof_touches_fluid[local_dof_indices[i]] = true;
	  else 
	    dof_touches_solid[local_dof_indices[i]] = true;
	}
    }

  constraints_fluid_test.clear ();
  unsigned int n_interface_dofs = 0;
  for (types::global_dof_index i=0; i<dof_handler.n_dofs(); ++i)
    if (dof_is_displacement[i] && dof_touches_fluid[i] && dof_touches_solid[i])
      {
	constraints_fluid_test.add_line (i);
	++n_interface_dofs;
      }
  // All other lines (Dirichlet values, hanging nodes) as before
  constraints_fluid_test.merge (constraints, 
				AffineConstraints<double>::left_object_wins);
  constraints_fluid_test.close ();

  std::cout << "Interface displacement test functions removed: "
	    << n_interface_dofs << std::endl;
}


// In this function, we assemble the Jacobian matrix
// for the Newton iteration. The fluid and the structure 
// equations are computed on different sub-domains
// in the mesh and ask for the corresponding 
// material ids. The fluid equations are defined on 
// mesh cells with the material id == 0 and the structure
// equations on cells with the material id == 1. 
//
// To compensate the well-known problem in fluid
// dynamics on the outflow boundary, we also
// add some correction term on the outflow boundary.
// This relation is known as `do-nothing' condition.
// In the inner loops of the local_cell_matrix, the 
// time dependent equations are discretized with
// a finite difference scheme. 
// Quasi-stationary processes (FSI 1) can be computed 
// by the BE scheme. The other two schemes are useful 
// for non-stationary computations (FSI 2 and FSI 3).
//
// Assembling of the inner most loop is treated with help of 
// the fe.system_to_component_index(j).first function from
// the library. 
// Using this function makes the assembling process much faster
// than running over all local degrees of freedom. 
template <int dim>
void FSI_ALE_Problem<dim>::assemble_system_matrix ()
{
  //timer.enter_section("Assemble Matrix.");
  TimerOutput::Scope t(timer, "Assemble Matrix.");
  system_matrix=0;
     
  QGauss<dim>   quadrature_formula(degree+2);  
  QGauss<dim-1> face_quadrature_formula(degree+2);

  FEValues<dim> fe_values (fe, quadrature_formula,
                           update_values    |
                           update_quadrature_points  |
                           update_JxW_values |
                           update_gradients);
  
  FEFaceValues<dim> fe_face_values (fe, face_quadrature_formula, 
				    update_values         | update_quadrature_points  |
				    update_normal_vectors | update_gradients |
				    update_JxW_values);
   
  const unsigned int   dofs_per_cell   = fe.dofs_per_cell;
  
  const unsigned int   n_q_points      = quadrature_formula.size();
  const unsigned int n_face_q_points   = face_quadrature_formula.size();

  FullMatrix<double>   local_matrix (dofs_per_cell, dofs_per_cell);

  std::vector<types::global_dof_index> local_dof_indices (dofs_per_cell); 
		

  // Now, we are going to use the 
  // FEValuesExtractors to determine
  // the four principle variables
  const FEValuesExtractors::Vector velocities (0);
  const FEValuesExtractors::Vector displacements (dim); // 3
  const FEValuesExtractors::Scalar pressure (dim+dim); // 6
  const FEValuesExtractors::Vector displacements_w (dim+dim+1); // 7

  // We declare Vectors and Tensors for 
  // the solutions at the previous Newton iteration:
  std::vector<Vector<double> > old_solution_values (n_q_points, 
				 		    Vector<double>(dim+dim+dim+1));

  std::vector<std::vector<Tensor<1,dim> > > old_solution_grads (n_q_points, 
								std::vector<Tensor<1,dim> > (dim+dim+dim+1));

  std::vector<Vector<double> >  old_solution_face_values (n_face_q_points, 
							  Vector<double>(dim+dim+dim+1));
       
  std::vector<std::vector<Tensor<1,dim> > > old_solution_face_grads (n_face_q_points, 
								     std::vector<Tensor<1,dim> > (dim+dim+dim+1));
    

  // We declare Vectors and Tensors for 
  // the solution at the previous time step:
   std::vector<Vector<double> > old_timestep_solution_values (n_q_points, 
				 		    Vector<double>(dim+dim+dim+1));


  std::vector<std::vector<Tensor<1,dim> > > old_timestep_solution_grads (n_q_points, 
  					  std::vector<Tensor<1,dim> > (dim+dim+dim+1));


  std::vector<Vector<double> >   old_timestep_solution_face_values (n_face_q_points, 
								    Vector<double>(dim+dim+dim+1));
  
    
  std::vector<std::vector<Tensor<1,dim> > >  old_timestep_solution_face_grads (n_face_q_points, 
									       std::vector<Tensor<1,dim> > (dim+dim+dim+1));
   
  // Declaring test functions:
  std::vector<Tensor<1,dim> > phi_i_v (dofs_per_cell); 
  std::vector<Tensor<2,dim> > phi_i_grads_v(dofs_per_cell);
  std::vector<double>         phi_i_p(dofs_per_cell);   
  std::vector<Tensor<1,dim> > phi_i_u (dofs_per_cell); 
  std::vector<Tensor<2,dim> > phi_i_grads_u(dofs_per_cell);
  std::vector<Tensor<1,dim> > phi_i_w (dofs_per_cell); 
  std::vector<Tensor<2,dim> > phi_i_grads_w(dofs_per_cell);

  // This is the identity matrix in two dimensions:
  const Tensor<2,dim> Identity = ALE_Transformations
    ::get_Identity<dim> ();
 				     				   
  typename DoFHandler<dim>::active_cell_iterator
    cell = dof_handler.begin_active(),
    endc = dof_handler.end();
  
  for (; cell!=endc; ++cell)
    { 
      if (cell->subdomain_id() != this_mpi_process)
	continue;

      fe_values.reinit (cell);
      local_matrix = 0;
      
      // We need the cell diameter to control the fluid mesh motion
      cell_diameter = cell->diameter();
      
      // Old Newton iteration values
      fe_values.get_function_values (solution, old_solution_values);
      fe_values.get_function_gradients (solution, old_solution_grads);
      
      // Old_timestep_solution values
      fe_values.get_function_values (old_timestep_solution, old_timestep_solution_values);
      fe_values.get_function_gradients (old_timestep_solution, old_timestep_solution_grads);
      
      // Next, we run over all cells for the fluid equations
      // INFO: changed from 0 to 2
      if (cell->material_id() == 2)
	{
	  for (unsigned int q=0; q<n_q_points; ++q)
	    {
	      for (unsigned int k=0; k<dofs_per_cell; ++k)
		{
		  phi_i_v[k]       = fe_values[velocities].value (k, q);
		  phi_i_grads_v[k] = fe_values[velocities].gradient (k, q);
		  phi_i_p[k]       = fe_values[pressure].value (k, q);			      			 
		  phi_i_u[k]       = fe_values[displacements].value (k, q);
		  phi_i_grads_u[k] = fe_values[displacements].gradient (k, q);
		  phi_i_w[k]       = fe_values[displacements_w].value (k, q);
		  phi_i_grads_w[k] = fe_values[displacements_w].gradient (k, q);
		}
	      
	      // We build values, vectors, and tensors
	      // from information of the previous Newton step. These are introduced 
	      // for two reasons:
	      // First, these are used to perform the ALE mapping of the 
	      // fluid equations. Second, these terms are used to 
	      // make the notation as simple and self-explaining as possible:
	      const Tensor<2,dim> pI = ALE_Transformations		
		::get_pI<dim> (q, old_solution_values);
	      
	      const Tensor<1,dim> v = ALE_Transformations
		::get_v<dim> (q, old_solution_values);
	      
	      const Tensor<1,dim> u = ALE_Transformations
		::get_u<dim> (q,old_solution_values);
	      	    	      
	      const Tensor<2,dim> grad_v = ALE_Transformations
		::get_grad_v<dim> (q, old_solution_grads);	
	      
	      const Tensor<2,dim> grad_v_T = ALE_Transformations
		::get_grad_v_T<dim> (grad_v);

	      
	      const Tensor<2,dim> F = ALE_Transformations
		::get_F<dim> (q, old_solution_grads);	    
	      
	      const Tensor<2,dim> F_Inverse = ALE_Transformations
		::get_F_Inverse<dim> (F);
	      
	      const Tensor<2,dim> F_Inverse_T = ALE_Transformations
		::get_F_Inverse_T<dim> (F_Inverse);
	      
	      const double J = ALE_Transformations
		::get_J<dim> (F);


	      
	      // Stress tensor for the fluid in ALE notation	      
	      const Tensor<2,dim> sigma_ALE_except_pressure = NSE_in_ALE
		::get_stress_fluid_except_pressure_ALE<dim> (density_fluid, viscosity,
							     grad_v, grad_v_T, F_Inverse, F_Inverse_T );
	      // without the pressure: the latter is already entirely linearized in
	      // get_stress_fluid_ALE_1st_term_LinAll()
	      
	      // Further, we also need some information from the previous time steps
	      const Tensor<1,dim> old_timestep_v = ALE_Transformations
		::get_v<dim> (q, old_timestep_solution_values);

	      const Tensor<1,dim> old_timestep_u = ALE_Transformations
		::get_u<dim> (q, old_timestep_solution_values);
	      
	      const Tensor<2,dim> old_timestep_F = ALE_Transformations
		::get_F<dim> (q, old_timestep_solution_grads);
	      
	      const double old_timestep_J = ALE_Transformations
		::get_J<dim> (old_timestep_F);
	      
	      // Outer loop for dofs
	      for (unsigned int i=0; i<dofs_per_cell; ++i)
		{	
		  const Tensor<2,dim> pI_LinP = ALE_Transformations
		    ::get_pI_LinP<dim> (phi_i_p[i]);
		  
		  const Tensor<2,dim> grad_v_LinV = ALE_Transformations
		    ::get_grad_v_LinV<dim> (phi_i_grads_v[i]);

		  const Tensor<2,dim> F_LinU = ALE_Transformations		  
		    ::get_F_LinU<dim> (phi_i_grads_u[i]);
		  
		  const double J_LinU = J * trace(F_Inverse * F_LinU);
		  
		  const Tensor<2,dim> F_Inverse_LinU = - F_Inverse * F_LinU * F_Inverse;

		  const Tensor<2,dim> J_F_Inverse_T_LinU 
		    = J_LinU * transpose(F_Inverse) + J * transpose(F_Inverse_LinU);

		    
		  const Tensor<2,dim>  stress_fluid_ALE_1st_term_LinAll = NSE_in_ALE			
		    ::get_stress_fluid_ALE_1st_term_LinAll<dim> 
		    (pI, F_Inverse_T, J_F_Inverse_T_LinU, pI_LinP, J);
						      
		  const Tensor<2,dim> stress_fluid_ALE_2nd_term_LinAll = NSE_in_ALE
		    ::get_stress_fluid_ALE_2nd_term_LinAll_short 
		    (J_F_Inverse_T_LinU, sigma_ALE_except_pressure, grad_v, grad_v_LinV,								      
		     F_Inverse, F_Inverse_LinU,	J, viscosity, density_fluid);  

		  const Tensor<1,dim> convection_fluid_LinAll_short = NSE_in_ALE		    
		    ::get_Convection_LinAll_short<dim> 
		    (phi_i_grads_v[i], phi_i_v[i], J,J_LinU,						
		     F_Inverse, F_Inverse_LinU, v, grad_v, density_fluid);
	   

		  const double incompressibility_ALE_LinAll 
		    = J_LinU * trace(grad_v * F_Inverse) 
		    + J * trace(phi_i_grads_v[i] * F_Inverse + grad_v * F_Inverse_LinU);
	     	    	      	    	     
		  const Tensor<1,dim> accelaration_term_LinAll = NSE_in_ALE
		    ::get_accelaration_term_LinAll 
		    (phi_i_v[i], v, old_timestep_v, J_LinU,
		     J, old_timestep_J, density_fluid);
	      
		  const Tensor<1,dim> convection_fluid_u_LinAll_short =  NSE_in_ALE
		    ::get_Convection_u_LinAll_short<dim> 
		    (phi_i_grads_v[i], phi_i_u[i], J,J_LinU, F_Inverse,
		     F_Inverse_LinU, u, grad_v, density_fluid);

		  const Tensor<1,dim> convection_fluid_u_old_LinAll_short = NSE_in_ALE
		    ::get_Convection_u_old_LinAll_short<dim> 
		    (phi_i_grads_v[i], J, J_LinU, F_Inverse,
		     F_Inverse_LinU, old_timestep_u, grad_v, density_fluid);

		  // Inner loop for dofs
		  for (unsigned int j=0; j<dofs_per_cell; ++j)
		    {	
		      // Fluid , NSE in ALE
		      const unsigned int comp_j = fe.system_to_component_index(j).first; 
		      if (comp_j == 0 || comp_j == 1 || comp_j == 2)
			{		
			  local_matrix(j,i) += (accelaration_term_LinAll * phi_i_v[j] +   
						timestep * theta *					  
						convection_fluid_LinAll_short * phi_i_v[j] - 					      
						convection_fluid_u_LinAll_short * phi_i_v[j] +
						convection_fluid_u_old_LinAll_short * phi_i_v[j] +
						timestep * scalar_product(stress_fluid_ALE_1st_term_LinAll, phi_i_grads_v[j]) +
						timestep * theta *
						scalar_product(stress_fluid_ALE_2nd_term_LinAll, phi_i_grads_v[j]) 					 
						) * fe_values.JxW(q);
			}					    
		      else if (comp_j == 3 || comp_j == 4 || comp_j == 5)
			{
			  // Biharmonic mesh motion, first equation
			  local_matrix(j,i) += (alpha_u * scalar_product(phi_i_grads_w[i], phi_i_grads_u[j])
						) * fe_values.JxW(q);
			}
		      else if (comp_j == 6)
			{
			  local_matrix(j,i) += (incompressibility_ALE_LinAll *  phi_i_p[j] 
						) * fe_values.JxW(q);		
			}
		      else if (comp_j >= 7)
			{
			  // Biharmonic mesh motion, second equation
			  local_matrix(j,i) += (alpha_w * (phi_i_w[i] * phi_i_w[j] - 
							   scalar_product(phi_i_grads_u[i], phi_i_grads_w[j])) 
						) * fe_values.JxW(q);
			}
		      // end j dofs  
		    }   
		  // end i dofs	  
		}   
	      // end n_q_points  
	    }    
	  	  
	  // We compute in the following
	  // one term on the outflow boundary. 
	  // This relation is well-know in the literature 
	  // as "do-nothing" condition. Therefore, we only
	  // ask for the corresponding color at the outflow 
	  // boundary that is 1 in our case.
	  for (unsigned int face=0; face<GeometryInfo<dim>::faces_per_cell; ++face)
	    {
	      if (cell->face(face)->at_boundary() &&		  
		  (cell->face(face)->boundary_id() == 1) 
		  )
		{
		  
		  fe_face_values.reinit (cell, face);
		  
		  fe_face_values.get_function_values (solution, old_solution_face_values);
		  fe_face_values.get_function_gradients (solution, old_solution_face_grads);	
		  
		  for (unsigned int q=0; q<n_face_q_points; ++q)
		    {
		      for (unsigned int k=0; k<dofs_per_cell; ++k)
			{
			  phi_i_v[k]       = fe_face_values[velocities].value (k, q);
			  phi_i_grads_v[k] = fe_face_values[velocities].gradient (k, q);		
			  phi_i_grads_u[k] = fe_face_values[displacements].gradient (k, q);
			}
		      
		      const Tensor<2,dim>  grad_v = ALE_Transformations
			::get_grad_v<dim> (q, old_solution_face_grads);
		      
		      const Tensor<2,dim> F = ALE_Transformations
			::get_F<dim> (q, old_solution_face_grads);
		      
		      const Tensor<2,dim> F_Inverse = ALE_Transformations
			::get_F_Inverse<dim> (F);
		      
		      const double J = ALE_Transformations
			::get_J<dim> (F);
		      
		      
		      for (unsigned int i=0; i<dofs_per_cell; ++i)
			{
			  const Tensor<2,dim> grad_v_LinV = ALE_Transformations
			    ::get_grad_v_LinV<dim> (phi_i_grads_v[i]);

			  const Tensor<2,dim> F_LinU = ALE_Transformations		  
			    ::get_F_LinU<dim> (phi_i_grads_u[i]);
			  
			  const double J_LinU = J * trace(F_Inverse * F_LinU);
			  
			  const Tensor<2,dim> F_Inverse_LinU = - F_Inverse * F_LinU * F_Inverse;
			  
			  const Tensor<2,dim> J_F_Inverse_T_LinU = J_LinU * transpose(F_Inverse) + J * transpose(F_Inverse_LinU);
			  
			  const Tensor<2,dim> stress_fluid_ALE_3rd_term_LinAll =  NSE_in_ALE
			    ::get_stress_fluid_ALE_3rd_term_LinAll_short<dim> 
			    (F_Inverse, F_Inverse_LinU, grad_v, grad_v_LinV,
			     viscosity, density_fluid, J, J_F_Inverse_T_LinU);
			  	
			  // Here, we multiply the symmetric part of fluid's stress tensor
			  // with the normal direction.
			  const Tensor<1,dim> neumann_value
			    = (stress_fluid_ALE_3rd_term_LinAll * fe_face_values.normal_vector(q));
			  
			  for (unsigned int j=0; j<dofs_per_cell; ++j)
			    {		     
			      const unsigned int comp_j = fe.system_to_component_index(j).first; 
			      if (comp_j == 0 || comp_j == 1 || comp_j == 2)
				{
				  local_matrix(j,i) -= (timestep * theta *
							neumann_value * phi_i_v[j] 
							) * fe_face_values.JxW(q);
				}
			      // end j    
			    } 
			  // end i
			}   
		      // end q_face_points
		    } 
		  // end if-routine face integrals
		}  	      
	      // end face integrals do-nothing
	    }   

	  
	  // This is the same as discussed in step-22:
	  cell->get_dof_indices (local_dof_indices);
	  // The only difference: rows and columns are treated with 
	  // different constraints in order to remove the displacement
	  // test functions on the interface.
	  constraints_fluid_test.distribute_local_to_global (local_matrix, local_dof_indices,
							     constraints, local_dof_indices,
							     system_matrix);
	  
	  // Finally, we arrive at the end for assembling the matrix
	  // for the fluid equations and step to the computation of the 
	  // structure terms:
	} 
      else if (cell->material_id() == 1)
	{	      
	  for (unsigned int q=0; q<n_q_points; ++q)
	    {	      
	      for (unsigned int k=0; k<dofs_per_cell; ++k)
		{
		  phi_i_v[k]       = fe_values[velocities].value (k, q);
		  phi_i_grads_v[k] = fe_values[velocities].gradient (k, q);
		  phi_i_p[k]       = fe_values[pressure].value (k, q);			      			 
		  phi_i_u[k]       = fe_values[displacements].value (k, q);
		  phi_i_grads_u[k] = fe_values[displacements].gradient (k, q);
		  phi_i_w[k]       = fe_values[displacements_w].value (k, q);
		  phi_i_grads_w[k] = fe_values[displacements_w].gradient (k, q);
		}
	      
	      // It is here the same as already shown for the fluid equations.
	      // First, we prepare things coming from the previous Newton
	      // iteration...
	      const Tensor<2,dim> F = ALE_Transformations
		::get_F<dim> (q, old_solution_grads);
	      
	      const Tensor<2,dim> F_T = ALE_Transformations
		::get_F_T<dim> (F);
	      

	      const Tensor<2,dim> E = Structure_Terms_in_ALE 
		::get_E<dim> (F_T, F, Identity);
	      
	      const double tr_E = Structure_Terms_in_ALE
		::get_tr_E<dim> (E);

	      	      
	      for (unsigned int i=0; i<dofs_per_cell; ++i)
		{	    	     		
		  const Tensor<2,dim> F_LinU = ALE_Transformations		  
		    ::get_F_LinU<dim> (phi_i_grads_u[i]);
		  
		     		       
		  // STVK: Green-Lagrange strain tensor derivatives
		  const Tensor<2,dim> E_LinU = 0.5 * (transpose(F_LinU) * F + transpose(F) * F_LinU);
		  
	  
		  const double tr_E_LinU = trace(E_LinU);
		       
		  // STVK
		  // Piola-kirchhoff stress structure STVK linearized in all directions 		  
		  Tensor<2,dim> piola_kirchhoff_stress_structure_STVK_LinALL;
		  piola_kirchhoff_stress_structure_STVK_LinALL = lame_coefficient_lambda * 
		    (F_LinU * tr_E * Identity + F * tr_E_LinU * Identity) 
		    + 2 * lame_coefficient_mu * (F_LinU * E + F * E_LinU);
		       
			   
		  for (unsigned int j=0; j<dofs_per_cell; ++j)
		    {
		      // STVK 
		      const unsigned int comp_j = fe.system_to_component_index(j).first; 
		      if (comp_j == 0 || comp_j == 1 || comp_j ==2)
			{
			  local_matrix(j,i) += (density_structure * phi_i_v[i] * phi_i_v[j] +   						   
						timestep * theta * scalar_product(piola_kirchhoff_stress_structure_STVK_LinALL, 
										  phi_i_grads_v[j]) 
						) * fe_values.JxW(q);      	
			}		     
		      else if (comp_j == 3 || comp_j == 4 || comp_j == 5)
			{
			  local_matrix(j,i) += (density_structure * 
						(phi_i_u[i] * phi_i_u[j] - timestep * theta * phi_i_v[i] * phi_i_u[j])						
						) *  fe_values.JxW(q);			  
			}
		      else if (comp_j == 6)
			{
			  local_matrix(j,i) += (phi_i_p[i] * phi_i_p[j]) * fe_values.JxW(q);      
			}
		      else if (comp_j >= 7)
			{
			  // Biharmonic mesh motion, second equation
			  local_matrix(j,i) += (alpha_w * (phi_i_w[i] * phi_i_w[j] - 
							   scalar_product(phi_i_grads_u[i], phi_i_grads_w[j])) 
						) * fe_values.JxW(q);
			}
		      // end j dofs
		    }  
		  // end i dofs		     
		}   
	      // end n_q_points 
	    }    

	  
	  cell->get_dof_indices (local_dof_indices);
	  constraints.distribute_local_to_global (local_matrix, local_dof_indices,
						  system_matrix);
	  // end if (second PDE: STVK material)  
	} 
      // end cell
    }   
  
  // The version of distribute_local_to_global() with different constraints for 
  // rows and columns does not write diagonal entries into constrained rows. 
  // The right hand side is zero therein.
  system_matrix.compress (VectorOperation::add);
  for (const types::global_dof_index i : locally_owned_dofs)
    if (constraints.is_constrained (i))
      system_matrix.set (i, i, 1.0);
  system_matrix.compress (VectorOperation::insert);
}



// In this function we assemble the semi-linear 
// of the right hand side of Newton's method (its residual).
// The framework is in principal the same as for the 
// system matrix.
template <int dim>
void
FSI_ALE_Problem<dim>::assemble_system_rhs ()
{
  //timer.enter_section("Assemble Rhs.");
  TimerOutput::Scope t(timer, "Assemble Rhs.");
  system_rhs=0;
  
  QGauss<dim>   quadrature_formula(degree+2);
  QGauss<dim-1> face_quadrature_formula(degree+2);

  FEValues<dim> fe_values (fe, quadrature_formula,
                           update_values    |
                           update_quadrature_points  |
                           update_JxW_values |
                           update_gradients);

  FEFaceValues<dim> fe_face_values (fe, face_quadrature_formula, 
				    update_values         | update_quadrature_points  |
				    update_normal_vectors | update_gradients |
				    update_JxW_values);

  const unsigned int   dofs_per_cell   = fe.dofs_per_cell;
  
  const unsigned int   n_q_points      = quadrature_formula.size();
  const unsigned int n_face_q_points   = face_quadrature_formula.size();
 
  Vector<double>       local_rhs (dofs_per_cell);

  std::vector<types::global_dof_index> local_dof_indices (dofs_per_cell);
  
  const FEValuesExtractors::Vector velocities (0);
  const FEValuesExtractors::Vector displacements (dim); 
  const FEValuesExtractors::Scalar pressure (dim+dim); 
  const FEValuesExtractors::Vector displacements_w (dim+dim+1); // 7
 
  std::vector<Vector<double> > 
    old_solution_values (n_q_points, Vector<double>(dim+dim+dim+1));

  std::vector<std::vector<Tensor<1,dim> > > 
    old_solution_grads (n_q_points, std::vector<Tensor<1,dim> > (dim+dim+dim+1));


  std::vector<Vector<double> > 
    old_solution_face_values (n_face_q_points, Vector<double>(dim+dim+dim+1));
  
  std::vector<std::vector<Tensor<1,dim> > > 
    old_solution_face_grads (n_face_q_points, std::vector<Tensor<1,dim> > (dim+dim+dim+1));
  
  std::vector<Vector<double> > 
    old_timestep_solution_values (n_q_points, Vector<double>(dim+dim+dim+1));

  std::vector<std::vector<Tensor<1,dim> > > 
    old_timestep_solution_grads (n_q_points, std::vector<Tensor<1,dim> > (dim+dim+dim+1));

  std::vector<Vector<double> > 
    old_timestep_solution_face_values (n_face_q_points, Vector<double>(dim+dim+dim+1));
     
  std::vector<std::vector<Tensor<1,dim> > > 
    old_timestep_solution_face_grads (n_face_q_points, std::vector<Tensor<1,dim> > (dim+dim+dim+1));
   
  
  typename DoFHandler<dim>::active_cell_iterator
    cell = dof_handler.begin_active(),
    endc = dof_handler.end();

  for (; cell!=endc; ++cell)
    { 
      if (cell->subdomain_id() != this_mpi_process)
	continue;

      fe_values.reinit (cell);	 
      local_rhs = 0;   	
      
      cell_diameter = cell->diameter();
      
      // old Newton iteration
      fe_values.get_function_values (solution, old_solution_values);
      fe_values.get_function_gradients (solution, old_solution_grads);
            
      // old timestep iteration
      fe_values.get_function_values (old_timestep_solution, old_timestep_solution_values);
      fe_values.get_function_gradients (old_timestep_solution, old_timestep_solution_grads);
      
      // Again, material_id == 0 corresponds to 
      // the domain for fluid equations
      // INFO : changed from 0 to 2
      if (cell->material_id() == 2)
	{
	  for (unsigned int q=0; q<n_q_points; ++q)
	    {	      
	      const Tensor<2,dim> pI = ALE_Transformations
		::get_pI<dim> (q, old_solution_values);
	      
	      const Tensor<1,dim> v = ALE_Transformations
		::get_v<dim> (q, old_solution_values);
	      
	      const Tensor<2,dim> grad_v = ALE_Transformations 
		::get_grad_v<dim> (q, old_solution_grads);
	      
	      const Tensor<1,dim> w = ALE_Transformations
		::get_w<dim> (q, old_solution_values); 
	      
	      const Tensor<2,dim> grad_w = ALE_Transformations 
		::get_grad_w<dim> (q, old_solution_grads);
	      
	      const Tensor<2,dim> grad_u = ALE_Transformations 
		::get_grad_u<dim> (q, old_solution_grads);
	      
	      const Tensor<2,dim> grad_v_T = ALE_Transformations
		::get_grad_v_T<dim> (grad_v);
	      
	      const Tensor<1,dim> u = ALE_Transformations
		::get_u<dim> (q, old_solution_values); 
	      
	      const Tensor<2,dim> F = ALE_Transformations
		::get_F<dim> (q, old_solution_grads);	       	     
	      
	      const Tensor<2,dim> F_Inverse = ALE_Transformations
		::get_F_Inverse<dim> (F);
	      
	      const Tensor<2,dim> F_Inverse_T = ALE_Transformations
		::get_F_Inverse_T<dim> (F_Inverse);
	      
	      const double J = ALE_Transformations
		::get_J<dim> (F);

	      
	      // This is the fluid stress tensor in ALE formulation
	      const Tensor<2,dim> sigma_ALE = NSE_in_ALE
		::get_stress_fluid_except_pressure_ALE<dim> 
		(density_fluid, viscosity, grad_v, grad_v_T, F_Inverse, F_Inverse_T );
	      	      	    	      
	      // We proceed by catching the previous time step values
	      const Tensor<1,dim> old_timestep_v = ALE_Transformations
		::get_v<dim> (q, old_timestep_solution_values);
	      
	      const Tensor<2,dim> old_timestep_grad_v = ALE_Transformations
		::get_grad_v<dim> (q, old_timestep_solution_grads);

	      const Tensor<2,dim> old_timestep_grad_v_T = ALE_Transformations
		::get_grad_v_T<dim> (old_timestep_grad_v);

	      const Tensor<1,dim> old_timestep_u = ALE_Transformations
		     ::get_u<dim> (q, old_timestep_solution_values);		 

	      const Tensor<2,dim> old_timestep_F = ALE_Transformations
		::get_F<dim> (q, old_timestep_solution_grads);
	       
	      const Tensor<2,dim> old_timestep_F_Inverse = ALE_Transformations
		::get_F_Inverse<dim> (old_timestep_F);
	       
	      const Tensor<2,dim> old_timestep_F_Inverse_T = ALE_Transformations
		::get_F_Inverse_T<dim> (old_timestep_F_Inverse);
	      
	      const double old_timestep_J = ALE_Transformations
		::get_J<dim> (old_timestep_F);
	      		   
	      // This is the fluid stress tensor in the ALE formulation
	      // at the previous time step
	      const Tensor<2,dim> old_timestep_sigma_ALE = NSE_in_ALE
		::get_stress_fluid_except_pressure_ALE<dim> 
		(density_fluid, viscosity, old_timestep_grad_v, old_timestep_grad_v_T, 
		 old_timestep_F_Inverse, old_timestep_F_Inverse_T );
		  	
	      Tensor<2,dim> stress_fluid;
	      stress_fluid.clear();
	      stress_fluid = (J * sigma_ALE * F_Inverse_T);
	      
	      Tensor<2,dim> fluid_pressure;
	      fluid_pressure.clear();
	      fluid_pressure = (-pI * J * F_Inverse_T);
	      	      	      
	      Tensor<2,dim> old_timestep_stress_fluid;
	      old_timestep_stress_fluid.clear();
	      old_timestep_stress_fluid = 
		(old_timestep_J * old_timestep_sigma_ALE * old_timestep_F_Inverse_T);
	  
	      const double incompressiblity_fluid = J * trace(grad_v * F_Inverse);

	      // Convection term of the fluid in the ALE formulation.
	      // We emphasize that the fluid convection term for
	      // non-stationary flow problems in ALE
	      // representation is difficult to derive.  	      
	      // For adequate discretization, the convection term will be 
	      // split into three smaller terms:
	      Tensor<1,dim> convection_fluid;
	      convection_fluid.clear();
	      convection_fluid = density_fluid * J * (grad_v * F_Inverse * v);
	    	     
	      // The second convection term for the fluid in the ALE formulation	      
	      Tensor<1,dim> convection_fluid_with_u;
	      convection_fluid_with_u.clear();
	      convection_fluid_with_u = 
		density_fluid * J * (grad_v * F_Inverse * u);
	      
	      // The third convection term for the fluid in the ALE formulation	      
	      Tensor<1,dim> convection_fluid_with_old_timestep_u;
	      convection_fluid_with_old_timestep_u.clear();
	      convection_fluid_with_old_timestep_u = 
		density_fluid * J * (grad_v * F_Inverse * old_timestep_u);
	      
	      // The convection term of the previous time step
	      Tensor<1,dim> old_timestep_convection_fluid;
	      old_timestep_convection_fluid.clear();
	      old_timestep_convection_fluid = 
		(density_fluid * old_timestep_J * 
		 (old_timestep_grad_v * old_timestep_F_Inverse * old_timestep_v));
	    
	      for (unsigned int i=0; i<dofs_per_cell; ++i)
		{
		  // Fluid, NSE in ALE
		  const unsigned int comp_i = fe.system_to_component_index(i).first; 
		  if (comp_i == 0 || comp_i == 1 || comp_i == 2)
		    {   		  
		      const Tensor<1,dim> phi_i_v = fe_values[velocities].value (i, q);
		      const Tensor<2,dim> phi_i_grads_v = fe_values[velocities].gradient (i, q);
		      
		      local_rhs(i) -= (density_fluid * (J + old_timestep_J)/2.0 * 
				       (v - old_timestep_v) * phi_i_v +				
				       timestep * theta * convection_fluid * phi_i_v +	
				       timestep * (1.0-theta) *
				       old_timestep_convection_fluid * phi_i_v -
				       (convection_fluid_with_u -
					convection_fluid_with_old_timestep_u) * phi_i_v +
				       timestep * scalar_product(fluid_pressure, phi_i_grads_v) +
				       timestep * theta * scalar_product(stress_fluid, phi_i_grads_v) +
				       timestep * (1.0-theta) *
				       scalar_product(old_timestep_stress_fluid, phi_i_grads_v) 			
				       ) *  fe_values.JxW(q);
		      
		    }		
		  else if (comp_i == 3 || comp_i == 4 || comp_i == 5)
		    {	
		      const Tensor<2,dim> phi_i_grads_u = fe_values[displacements].gradient (i, q);
		      
		      // Biharmonic mesh motion, first equation
		      local_rhs(i) -= (alpha_u * scalar_product(grad_w, phi_i_grads_u)
				       ) * fe_values.JxW(q);
		    }  
		  else if (comp_i == 6)
		    {
		      const double phi_i_p = fe_values[pressure].value (i, q);
		      local_rhs(i) -= (incompressiblity_fluid * phi_i_p
				       ) *  fe_values.JxW(q);
		    }
		  else if (comp_i >= 7)
		    {	
		      // Biharmonic mesh motion, second equation
		      const Tensor<1,dim> phi_i_w = fe_values[displacements_w].value (i, q);
		      const Tensor<2,dim> phi_i_grads_w = fe_values[displacements_w].gradient (i, q);
		      
		      local_rhs(i) -= alpha_w * (w * phi_i_w - scalar_product(grad_u, phi_i_grads_w)) *
			fe_values.JxW(q);
		    }  
		  // end i dofs  
		}  	     	   
	      // close n_q_points  
	    } 
	  	  	  	  
	  // As already discussed in the assembling method for the matrix,
	  // we have to integrate some terms on the outflow boundary:
	  for (unsigned int face=0; face<GeometryInfo<dim>::faces_per_cell; ++face)
	    {
	      if (cell->face(face)->at_boundary() && 		  
		  (cell->face(face)->boundary_id() == 1) 
		  )
		{
		  
		  fe_face_values.reinit (cell, face);
		  
		  fe_face_values.get_function_values (solution, old_solution_face_values);
		  fe_face_values.get_function_gradients (solution, old_solution_face_grads);
		  
		  fe_face_values.get_function_values (old_timestep_solution, old_timestep_solution_face_values);
		  fe_face_values.get_function_gradients (old_timestep_solution, old_timestep_solution_face_grads);			
		  
		  for (unsigned int q=0; q<n_face_q_points; ++q)
		    {	
		      // These are terms coming from the
		      // previous Newton iterations ...
		      const Tensor<2,dim> grad_v = ALE_Transformations
			::get_grad_v<dim> (q, old_solution_face_grads);
		      
		      const Tensor<2,dim> grad_v_T = ALE_Transformations
			::get_grad_v_T<dim> (grad_v);
		      
		      const Tensor<2,dim> F = ALE_Transformations
			::get_F<dim> (q, old_solution_face_grads);
		      
		      const Tensor<2,dim> F_Inverse = ALE_Transformations
			::get_F_Inverse<dim> (F);
		      
		      const Tensor<2,dim> F_Inverse_T = ALE_Transformations
			::get_F_Inverse_T<dim> (F_Inverse);
		      
		      const double J = ALE_Transformations
			::get_J<dim> (F);
		      
		      // ... and here from the previous time step iteration
		      const Tensor<2,dim> old_timestep_grad_v = ALE_Transformations
			::get_grad_v<dim> (q, old_timestep_solution_face_grads);
		      
		      const Tensor<2,dim> old_timestep_grad_v_T = ALE_Transformations
			::get_grad_v_T<dim> (old_timestep_grad_v);
		      
		      const Tensor<2,dim> old_timestep_F = ALE_Transformations
			::get_F<dim> (q, old_timestep_solution_face_grads);
		      
		      const Tensor<2,dim> old_timestep_F_Inverse = ALE_Transformations
			::get_F_Inverse<dim> (old_timestep_F);
		      
		      const Tensor<2,dim> old_timestep_F_Inverse_T = ALE_Transformations
			::get_F_Inverse_T<dim> (old_timestep_F_Inverse);
		      
		      const double old_timestep_J = ALE_Transformations
			::get_J<dim> (old_timestep_F);
		  		      
		      Tensor<2,dim> sigma_ALE_tilde;
		      sigma_ALE_tilde.clear();
		      sigma_ALE_tilde = 
			(density_fluid * viscosity * F_Inverse_T * grad_v_T);
		      
		      Tensor<2,dim> old_timestep_sigma_ALE_tilde;
		      old_timestep_sigma_ALE_tilde.clear();
		      old_timestep_sigma_ALE_tilde = 
			(density_fluid * viscosity * old_timestep_F_Inverse_T * old_timestep_grad_v_T);
		      
		      // Neumann boundary integral
		      Tensor<2,dim> stress_fluid_transposed_part;
		      stress_fluid_transposed_part.clear();
		      stress_fluid_transposed_part = (J * sigma_ALE_tilde * F_Inverse_T);
		      
		      Tensor<2,dim> old_timestep_stress_fluid_transposed_part;
		      old_timestep_stress_fluid_transposed_part.clear();		      
		      old_timestep_stress_fluid_transposed_part = 
			(old_timestep_J * old_timestep_sigma_ALE_tilde * old_timestep_F_Inverse_T);

		      const Tensor<1,dim> neumann_value
			= (stress_fluid_transposed_part * fe_face_values.normal_vector(q));
		      
		      const Tensor<1,dim> old_timestep_neumann_value
			= (old_timestep_stress_fluid_transposed_part * fe_face_values.normal_vector(q));
		      		     
		      for (unsigned int i=0; i<dofs_per_cell; ++i)
			{
			  const unsigned int comp_i = fe.system_to_component_index(i).first; 
			  if (comp_i == 0 || comp_i == 1 || comp_i == 2)
			    {  
			      local_rhs(i) +=  (timestep * theta * 
						 neumann_value * fe_face_values[velocities].value (i, q) +
						 timestep * (1.0-theta) *
						 old_timestep_neumann_value * 
						 fe_face_values[velocities].value (i, q)
						 ) * fe_face_values.JxW(q);					   
			    }
			  // end i
			}  
		      // end face_n_q_points    
		    }                                     
		} 
	    }  // end face integrals do-nothing condition

	  
	  cell->get_dof_indices (local_dof_indices);
	  constraints_fluid_test.distribute_local_to_global (local_rhs, local_dof_indices,
							     system_rhs);
	 
	  // Finally, we arrive at the end for assembling 
	  // the variational formulation for the fluid part and step to
	  // the assembling process of the structure terms:
	}   
      else if (cell->material_id() == 1)
	{	  
	  for (unsigned int q=0; q<n_q_points; ++q)
	    {		 		 	      
	      const Tensor<1,dim> v = ALE_Transformations
		::get_v<dim> (q, old_solution_values);
	      
	      const Tensor<1,dim> u = ALE_Transformations
		::get_u<dim> (q, old_solution_values);
	      
	      const Tensor<1,dim> w = ALE_Transformations
		::get_w<dim> (q, old_solution_values); 
	      
	      const Tensor<2,dim> grad_u = ALE_Transformations 
		::get_grad_u<dim> (q, old_solution_grads);
	      
	      const Tensor<2,dim> F = ALE_Transformations
		::get_F<dim> (q, old_solution_grads);
	      
	      const Tensor<2,dim> F_T = ALE_Transformations
		::get_F_T<dim> (F);
	      
	      const Tensor<2,dim> Identity = ALE_Transformations
		::get_Identity<dim> ();
	      
	      const Tensor<2,dim> F_Inverse = ALE_Transformations
		::get_F_Inverse<dim> (F);
	      
	      const Tensor<2,dim> F_Inverse_T = ALE_Transformations
		::get_F_Inverse_T<dim> (F_Inverse);
	      
	      const double J = ALE_Transformations
		::get_J<dim> (F);
	      
	      const Tensor<2,dim> E = Structure_Terms_in_ALE
		::get_E<dim> (F_T, F, Identity);
	      
	      const double tr_E = Structure_Terms_in_ALE
		::get_tr_E<dim> (E);
	      
	      // Previous time step values
	      const Tensor<1,dim> old_timestep_v = ALE_Transformations
		::get_v<dim> (q, old_timestep_solution_values);
	      
	      const Tensor<1,dim> old_timestep_u = ALE_Transformations
		::get_u<dim> (q, old_timestep_solution_values);
	      
	      const Tensor<2,dim> old_timestep_F = ALE_Transformations
		::get_F<dim> (q, old_timestep_solution_grads);
	      
	      const Tensor<2,dim> old_timestep_F_Inverse = ALE_Transformations
		::get_F_Inverse<dim> (old_timestep_F);
	      
	      const Tensor<2,dim> old_timestep_F_T = ALE_Transformations
		::get_F_T<dim> (old_timestep_F);
	      
	      const Tensor<2,dim> old_timestep_F_Inverse_T = ALE_Transformations
		::get_F_Inverse_T<dim> (old_timestep_F_Inverse);
	      
	      const double old_timestep_J = ALE_Transformations
		::get_J<dim> (old_timestep_F);
	      
	      const Tensor<2,dim> old_timestep_E = Structure_Terms_in_ALE
		::get_E<dim> (old_timestep_F_T, old_timestep_F, Identity);
	      
	      const double old_timestep_tr_E = Structure_Terms_in_ALE
		::get_tr_E<dim> (old_timestep_E);
	      
	      
	      // STVK structure model
	      Tensor<2,dim> sigma_structure_ALE;
	      sigma_structure_ALE.clear();
	      sigma_structure_ALE = (1.0/J *
				     F * (lame_coefficient_lambda *
					  tr_E * Identity +
					  2 * lame_coefficient_mu *
					  E) * 
				     F_T);
	      
	      
	      Tensor<2,dim> stress_term;
	      stress_term.clear();
	      stress_term = (J * sigma_structure_ALE * F_Inverse_T);
	      
	      Tensor<2,dim> old_timestep_sigma_structure_ALE;
	      old_timestep_sigma_structure_ALE.clear();
	      old_timestep_sigma_structure_ALE = (1.0/old_timestep_J *
						  old_timestep_F * (lame_coefficient_lambda *
								    old_timestep_tr_E * Identity +
								    2 * lame_coefficient_mu *
								    old_timestep_E) * 
						  old_timestep_F_T);
	      
	      Tensor<2,dim> old_timestep_stress_term;
	      old_timestep_stress_term.clear();
	      old_timestep_stress_term = (old_timestep_J * old_timestep_sigma_structure_ALE * old_timestep_F_Inverse_T);
	      	
	      // Attention: normally no time
	      Tensor<1,dim> structure_force;
	      structure_force.clear();
	      structure_force[0] = density_structure * force_structure_x;
	      structure_force[1] = density_structure * force_structure_y;
	      structure_force[2] = density_structure * force_structure_z;
	      
	      Tensor<1,dim> old_timestep_structure_force;
	      old_timestep_structure_force.clear();
	      old_timestep_structure_force[0] = density_structure * force_structure_x;
	      old_timestep_structure_force[1] = density_structure * force_structure_y;
	      old_timestep_structure_force[2] = density_structure * force_structure_z;
	    
      
	      for (unsigned int i=0; i<dofs_per_cell; ++i)
		{
		  // STVK structure model
		  const unsigned int comp_i = fe.system_to_component_index(i).first; 
		  if (comp_i == 0 || comp_i == 1 || comp_i == 2)
		    { 
		      const Tensor<1,dim> phi_i_v = fe_values[velocities].value (i, q);
		      const Tensor<2,dim> phi_i_grads_v = fe_values[velocities].gradient (i, q);
		      
		      local_rhs(i) -= (density_structure * (v - old_timestep_v) * phi_i_v +
				       timestep * theta * scalar_product(stress_term,phi_i_grads_v) +  
				       timestep * (1.0-theta) * scalar_product(old_timestep_stress_term, phi_i_grads_v) 
				       - timestep * theta * structure_force * phi_i_v   
				       - timestep * (1.0 - theta) * old_timestep_structure_force * phi_i_v 
				       ) * fe_values.JxW(q);    
		      
		    }		
		  else if (comp_i == 3 || comp_i == 4 || comp_i == 5)
		    {
		      const Tensor<1,dim> phi_i_u = fe_values[displacements].value (i, q);
		      local_rhs(i) -=  (density_structure * 
					((u - old_timestep_u) * phi_i_u -
					 timestep * (theta * v + (1.0-theta) * 
						     old_timestep_v) * phi_i_u)
					) * fe_values.JxW(q);    
		      
		    }
		  else if (comp_i == 6)
		    {
		      const double phi_i_p = fe_values[pressure].value (i, q);
		      local_rhs(i) -= (old_solution_values[q](dim+dim) * phi_i_p) * fe_values.JxW(q);  
		      
		    }
		  else if (comp_i >= 7)
		    {	
		      // Biharmonic mesh motion, second equation
		      const Tensor<1,dim> phi_i_w = fe_values[displacements_w].value (i, q);
		      const Tensor<2,dim> phi_i_grads_w = fe_values[displacements_w].gradient (i, q);
		      
		      local_rhs(i) -= alpha_w * (w * phi_i_w - scalar_product(grad_u, phi_i_grads_w)) *
			fe_values.JxW(q);
		    }  
		  // end i	  
		} 	
	      // end n_q_points 		   
	    } 
	  
	  cell->get_dof_indices (local_dof_indices);
	  constraints.distribute_local_to_global (local_rhs, local_dof_indices,
						  system_rhs);
	  
	// end if (for STVK material)  
	}   
      
    }  // end cell
      
  //timer.exit_section();

  // Sum up the contributions of all processes
  for (unsigned int b=0; b<system_rhs.n_blocks(); ++b)
    Utilities::MPI::sum (ArrayView<const double> (system_rhs.block(b).begin(), 
						  system_rhs.block(b).size()),
			 mpi_communicator,
			 ArrayView<double> (system_rhs.block(b).begin(), 
					    system_rhs.block(b).size()));
}


// Here, we impose boundary conditions
// for the whole system. The fluid inflow 
// is prescribed by a parabolic profile. The usual
// structure displacement shall be fixed  
// at all outer boundaries. Consequently
// our formulation of the mixed biharmonic equation
// requires no Dirichlet zero values for the 
// second displacement variable $w$ (see the
// standard literature to elasticity and Ciarlet).
// The pressure variable is not subjected to any
// Dirichlet boundary conditions and is left free 
// in this method. Please note, that 
// the interface between fluid and structure has no
// physical boundary due to our formulation. Interface
// conditions are automatically fulfilled: that is 
// one major advantage of the `monolithic' formulation.
template <int dim>
void
FSI_ALE_Problem<dim>::set_bc_in_initial_newton_guess (const double time)
{ 
    std::map<types::global_dof_index,double> boundary_values;  
    std::vector<bool> component_mask (dim+dim+dim+1, true);
    // (Scalar) pressure
    component_mask[dim+dim] = false;  

    // Additional displacement w: no Dirichlet conditions. Hence, d_n u = 0 is 
    // imposed weakly on the outer boundary
    for (unsigned int c=dim+dim+1; c<dim+dim+dim+1; ++c)
      component_mask[c] = false;
 
    // inflow
    VectorTools::interpolate_boundary_values (dof_handler,
					      0,
					      BoundaryParabola<dim>(time,test_case),
					      boundary_values,
					      component_mask);    

    // top / side
    VectorTools::interpolate_boundary_values (dof_handler,
                                              2,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
                                              boundary_values,
                                              component_mask);

    // top / side
  VectorTools::interpolate_boundary_values (dof_handler,
                                              4,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
                                              boundary_values,
                                              component_mask);
  
  // Cylinder
  VectorTools::interpolate_boundary_values (dof_handler,
					      80,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
					      boundary_values,
					      component_mask);
    
  // Solid attached to cylinder
    VectorTools::interpolate_boundary_values (dof_handler,
					      81,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
					      boundary_values,
					      component_mask);
    
    component_mask[0] = false;
    component_mask[1] = false;   
    component_mask[2] = false;   
    
    
    VectorTools::interpolate_boundary_values (dof_handler,
					      1,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
					      boundary_values,
					      component_mask);
    
    for (typename std::map<types::global_dof_index, double>::const_iterator
	   i = boundary_values.begin();
	 i != boundary_values.end();
	 ++i)
      solution(i->first) = i->second;
    
}

// This function applies boundary conditions 
// to the Newton iteration steps. For all variables that
// have Dirichlet conditions on some (or all) parts
// of the outer boundary, we apply zero-Dirichlet
// conditions, now. 
template <int dim>
void
FSI_ALE_Problem<dim>::set_bc_in_subsequent_newton_iter ()
{
    std::vector<bool> component_mask (dim+dim+dim+1, true);
    component_mask[dim+dim] = false;  // p

    // Additional displacement w: no Dirichlet conditions. Hence, d_n u = 0 is 
    // imposed weakly on the outer boundary
    for (unsigned int c=dim+dim+1; c<dim+dim+dim+1; ++c)
      component_mask[c] = false;

   
    // Inflow boundary
    VectorTools::interpolate_boundary_values (dof_handler,
					      0,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),                                             
					      constraints,
					      component_mask); 

    VectorTools::interpolate_boundary_values (dof_handler,
                                              2,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
                                              constraints,
                                              component_mask);

    VectorTools::interpolate_boundary_values (dof_handler,
                                              4,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
                                              constraints,
                                              component_mask);

    VectorTools::interpolate_boundary_values (dof_handler,
                                              80,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
                                              constraints,
                                              component_mask);
    VectorTools::interpolate_boundary_values (dof_handler,
					      81,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
					      constraints,
					      component_mask);       
    // Outflow boundary
    component_mask[0] = false;
    component_mask[1] = false;
    component_mask[2] = false;
    
    VectorTools::interpolate_boundary_values (dof_handler,
					      1,
					      dealii::Functions::ZeroFunction<dim>(dim+dim+dim+1),  
					      constraints,
					      component_mask);
}  

// In this function, we solve the linear systems
// inside the nonlinear Newton iteration. We only
// use a direct solver, namely MUMPS (via PETSc or Trilinos/Amesos).
// The reason is twofold:
// First, the focus of this implementation is 
// more on time-dependent problems. Hence, a huge 
// amount of spatial degrees of freedom is not our 
// primal goal. For this, a direct solver is an adequate tool.
// Second, the devolpement of an iterative solver based on the
// GMRES scheme for instance, is difficult to derive. Only a few
// results are known in the literature so far. However,
// Baerbel Janssen and the author have already had a first try 
// for our implementation at hand (that is working, of coarse) but suffers
// from a good preconditioner for the GMRES scheme 
// (Lit. B. Janssen, T. Wick, ECCOMAS 2010). This lack
// will be resolved in upcoming work but we invite everybody to 
// collaborate with us if he/she has a resonable idea.   
template <int dim>
void 
FSI_ALE_Problem<dim>::solve () 
{
  //timer.enter_section("Solve linear system.");
  TimerOutput::Scope t(timer, "Solve linear system.");
  LA::MPI::Vector sol (locally_owned_dofs, mpi_communicator);
  LA::MPI::Vector rhs (locally_owned_dofs, mpi_communicator);
  for (const types::global_dof_index i : locally_owned_dofs)
    rhs(i) = system_rhs(i);
  rhs.compress (VectorOperation::insert);
  
  // PETSc: the matrix is factorized in the first call for a new object A_direct, 
  // further calls use this factorization again.
#ifdef FSI_USE_PETSC
  A_direct->solve (system_matrix, sol, rhs); 
#else
  A_direct->solve (sol, rhs); 
#endif

  // Not all interfaces report a failure of MUMPS. Hence, we check the residual.
  LA::MPI::Vector res (locally_owned_dofs, mpi_communicator);
  const double rhs_norm = rhs.l2_norm();
  AssertThrow (system_matrix.residual (res, sol, rhs) <= 1.0e-6 * rhs_norm,
	       ExcMessage ("MUMPS did not solve the linear system."));

  // Collect the entire solution on each process
  newton_update = Vector<double> (sol);
  
  constraints.distribute (newton_update);
  //timer.exit_section();
}

// This is the Newton iteration with simple linesearch backtracking 
// to solve the 
// non-linear system of equations. First, we declare some
// standard parameters of the solution method. Addionally,
// we also implement an easy line search algorithm. 
template <int dim>
void FSI_ALE_Problem<dim>::newton_iteration (const double time) 
					       
{ 
  Timer timer_newton;
  const double lower_bound_newton_residual = 1.0e-8; 
  const unsigned int max_no_newton_steps  = 20;

  // Decision whether the system matrix should be build
  // at each Newton step
  const double nonlinear_rho = 0.1; 
 
  // Line search parameters
  unsigned int line_search_step;
  const unsigned int  max_no_line_search_steps = 10;
  const double line_search_damping = 0.6;
  double new_newton_residual;
  
  // Application of the initial boundary conditions to the 
  // variational equations:
  set_bc_in_initial_newton_guess (time);
  assemble_system_rhs();

  double newton_residual = system_rhs.linfty_norm(); 
  double old_newton_residual = newton_residual;
  double initial_newton_residual = newton_residual;
  unsigned int newton_step = 1;
   
  if (newton_residual < lower_bound_newton_residual)
    {
      std::cout << '\t' 
		<< std::scientific 
		<< newton_residual 
		<< std::endl;     
    }
  
  while ((newton_residual > lower_bound_newton_residual &&
	  (newton_residual/initial_newton_residual) > lower_bound_newton_residual) &&
	 newton_step < max_no_newton_steps)
    {
      timer_newton.start();
      old_newton_residual = newton_residual;
      
      assemble_system_rhs();
      newton_residual = system_rhs.linfty_norm();

      if (newton_residual < lower_bound_newton_residual)
	{
	  std::cout << '\t' 
		    << std::scientific 
		    << newton_residual << std::endl;
	  break;
	}
  
      if (newton_residual/old_newton_residual > nonlinear_rho)
	{
	  assemble_system_matrix ();
	  // Only factorize when matrix is re-built
	  {
	    // Attention: we need a new object for each new matrix. Otherwise, PETSc 
	    // keeps the old factorization, and Trilinos crashes (deal.II 9.6).
#ifdef FSI_USE_PETSC
	    A_direct = std::make_unique<LA::DirectSolver> (direct_solver_control);
#else
	    TimerOutput::Scope t(timer, "Factorize (MUMPS).");
	    A_direct = std::make_unique<LA::DirectSolver> (system_matrix);
#endif
	  }     
	}	

      // Solve Ax = b
      solve ();	  
        
      line_search_step = 0;	  
      for ( ; 
	    line_search_step < max_no_line_search_steps; 
	    ++line_search_step)
	{	     					 
	  solution += newton_update;
	  
	  assemble_system_rhs ();			
	  new_newton_residual = system_rhs.linfty_norm();
	  
	  if (new_newton_residual < newton_residual)
	      break;
	  else 	  
	    solution -= newton_update;
	  
	  newton_update *= line_search_damping;
	}	   
     
      timer_newton.stop();
      
      std::cout << std::setprecision(5) <<newton_step << '\t' 
		<< std::scientific << newton_residual << '\t'
		<< std::scientific << newton_residual/old_newton_residual  <<'\t' ;
      if (newton_residual/old_newton_residual > nonlinear_rho)
	std::cout << "r" << '\t' ;
      else 
	std::cout << " " << '\t' ;
      std::cout << line_search_step  << '\t' 
		<< std::scientific << timer_newton.cpu_time ()
		<< std::endl;


      // Updates
      timer_newton.reset();
      newton_step++;      
    }
}

// This function is known from almost all other 
// tutorial steps in deal.II.
template <int dim>
void
FSI_ALE_Problem<dim>::output_results (const unsigned int refinement_cycle,
			      const BlockVector<double> output_vector)  const
{
  if (this_mpi_process != 0)
    return;


//  std::vector<std::string> solution_names (dim, "velocity"); 
//  solution_names.push_back ("displacement");
//  solution_names.push_back ("displacement");
//  solution_names.push_back ("p_fluid");
//   
//  std::vector<DataComponentInterpretation::DataComponentInterpretation>
//    data_component_interpretation
//    (dim+dim, DataComponentInterpretation::component_is_part_of_vector);
//
//  data_component_interpretation
//    .push_back (DataComponentInterpretation::component_is_scalar);

  std::vector<std::string> solution_names; 
  solution_names.push_back ("x_velo");
  solution_names.push_back ("y_velo"); 
  solution_names.push_back ("z_velo");  
  solution_names.push_back ("x_dis");
  solution_names.push_back ("y_dis");
  solution_names.push_back ("z_dis");
  solution_names.push_back ("p_fluid");
  solution_names.push_back ("x_dis_w");
  solution_names.push_back ("y_dis_w");
  solution_names.push_back ("z_dis_w");
   
  std::vector<DataComponentInterpretation::DataComponentInterpretation>
    data_component_interpretation
    (dim+dim+dim+1, DataComponentInterpretation::component_is_scalar);


  DataOut<dim> data_out;
  data_out.attach_dof_handler (dof_handler);  
   
  data_out.add_data_vector (output_vector, solution_names,
			    DataOut<dim>::type_dof_data,
			    data_component_interpretation);
  
  data_out.build_patches (2);

  std::string filename_basis;
  filename_basis  = "solution_fsi_1_"; 
   
  std::ostringstream filename;

  std::cout << "------------------" << std::endl;
  std::cout << "Write solution" << std::endl;
  std::cout << "------------------" << std::endl;
  std::cout << std::endl;
  filename << filename_basis
	   << Utilities::int_to_string (refinement_cycle, 5)
	   << ".vtk";
  
  std::ofstream output (filename.str().c_str());
  data_out.write_vtk (output);

}

// With help of this function, we extract 
// point values for a certain component from our
// discrete solution. We use it to gain the 
// displacements of the structure in the x- and y-directions.
template <int dim>
double FSI_ALE_Problem<dim>::compute_point_value (Point<dim> p, 
					       const unsigned int component) const  
{
 
  Vector<double> tmp_vector(dim+dim+dim+1);
  VectorTools::point_value (dof_handler, 
			    solution, 
			    p, 
			    tmp_vector);
  
  return tmp_vector(component);
}

// Now, we arrive at the function that is responsible 
// to compute the line integrals for the drag and the lift. Note, that 
// by a proper transformation via the Gauss theorem, the both 
// quantities could also be achieved by domain integral computation. 
// Nevertheless, we choose the line integration because deal.II provides
// all routines for face value evaluation. 
template <int dim>
void FSI_ALE_Problem<dim>::compute_drag_lift_fsi_fluid_tensor()
{
   const QGauss<dim-1> face_quadrature_formula (3);
  FEFaceValues<dim> fe_face_values (fe, face_quadrature_formula, 
				    update_values | update_gradients | update_normal_vectors | 
				    update_JxW_values);
  
  const unsigned int dofs_per_cell = fe.dofs_per_cell;
  const unsigned int n_face_q_points = face_quadrature_formula.size();

  std::vector<types::global_dof_index> local_dof_indices (dofs_per_cell);
  std::vector<Vector<double> >  face_solution_values (n_face_q_points, 
						      Vector<double> (dim+dim+dim+1));

   std::vector<std::vector<Tensor<1,dim> > > 
     face_solution_grads (n_face_q_points, std::vector<Tensor<1,dim> > (dim+dim+dim+1));

   Tensor<1,dim> drag_lift_value;

   typename DoFHandler<dim>::active_cell_iterator
     cell = dof_handler.begin_active(),
     endc = dof_handler.end();

   for (; cell!=endc; ++cell)
     {
       for (unsigned int face=0; face<GeometryInfo<dim>::faces_per_cell; ++face)
	 if (cell->material_id() == 2) // fluid cells
	 if (cell->face(face)->at_boundary() && 
	     (cell->face(face)->boundary_id()==80 ||
	      cell->face(face)->boundary_id()==81))
	   {
	     fe_face_values.reinit (cell, face);
	     fe_face_values.get_function_values (solution, face_solution_values);
	     fe_face_values.get_function_gradients (solution, face_solution_grads);
	 	      
	     for (unsigned int q_point=0; q_point<n_face_q_points; ++q_point)
	       {	       
		 const Tensor<2,dim> pI = ALE_Transformations
		   ::get_pI<dim> (q_point, face_solution_values);
		 

		   const Tensor<2,dim> grad_v = ALE_Transformations 
		     ::get_grad_v<dim> (q_point, face_solution_grads);
		   
		   const Tensor<2,dim> grad_v_T = ALE_Transformations
		     ::get_grad_v_T<dim> (grad_v);
		 		      
		   const Tensor<2,dim> F = ALE_Transformations
		     ::get_F<dim> (q_point, face_solution_grads);	       	     
	       
		   const Tensor<2,dim> F_Inverse = ALE_Transformations
		     ::get_F_Inverse<dim> (F);

		   const Tensor<2,dim> F_Inverse_T = ALE_Transformations
		     ::get_F_Inverse_T<dim> (F_Inverse);
		   
		   const double J = ALE_Transformations
		     ::get_J<dim> (F);

		   const Tensor<2,dim> sigma_ALE = NSE_in_ALE
		     ::get_stress_fluid_except_pressure_ALE<dim> 
		     (density_fluid, viscosity, 
		      grad_v, grad_v_T, F_Inverse, F_Inverse_T );
		   
		   Tensor<2,dim> stress_fluid;
		   stress_fluid.clear();
		   stress_fluid = (J * sigma_ALE * F_Inverse_T);
		   
		   Tensor<2,dim> fluid_pressure;
		   fluid_pressure.clear();
		   fluid_pressure = (-pI * J * F_Inverse_T);
	  
		   drag_lift_value -= (stress_fluid + fluid_pressure) * 
		     fe_face_values.normal_vector(q_point)* fe_face_values.JxW(q_point); 
	    
	       }
	   } // end boundary 80 and 81 for fluid

       
       // Forces on the plate. The interface is integrated from the FLUID cells: 
       // seen from the solid cells, the normal vector has the opposite sign, and 
       // p = 0 therein, i.e., the pressure contribution would be missing.
       if (cell->material_id() == 2)
	 {
	   for (unsigned int face=0; face<GeometryInfo<dim>::faces_per_cell; ++face)
	     if (!cell->face(face)->at_boundary() &&
		 cell->neighbor(face)->material_id() == 1)
		 {
		   fe_face_values.reinit (cell, face);
		   fe_face_values.get_function_values (solution, face_solution_values);
		   fe_face_values.get_function_gradients (solution, face_solution_grads);
		   
		   for (unsigned int q_point=0; q_point<n_face_q_points; ++q_point)
		     {

		         // actual timestep values
		   const Tensor<2,dim> pI = ALE_Transformations
		     ::get_pI<dim> (q_point, face_solution_values);
		   
		   const Tensor<2,dim> grad_v = ALE_Transformations 
		     ::get_grad_v<dim> (q_point, face_solution_grads);
		   
		   const Tensor<2,dim> grad_v_T = ALE_Transformations
		     ::get_grad_v_T<dim> (grad_v);
		 		      
		   const Tensor<2,dim> F = ALE_Transformations
		     ::get_F<dim> (q_point, face_solution_grads);	       	     
	       
		   const Tensor<2,dim> F_Inverse = ALE_Transformations
		     ::get_F_Inverse<dim> (F);

		   const Tensor<2,dim> F_Inverse_T = ALE_Transformations
		     ::get_F_Inverse_T<dim> (F_Inverse);
		   
		   const double J = ALE_Transformations
		     ::get_J<dim> (F);

		   const Tensor<2,dim> sigma_ALE = NSE_in_ALE
		     ::get_stress_fluid_except_pressure_ALE<dim> 
		     (density_fluid, viscosity, 
		      grad_v, grad_v_T, F_Inverse, F_Inverse_T );
		   
		   Tensor<2,dim> stress_fluid;
		   stress_fluid.clear();
		   stress_fluid = (J * sigma_ALE * F_Inverse_T);
		   
		   Tensor<2,dim> fluid_pressure;
		   fluid_pressure.clear();
		   fluid_pressure = (-pI * J * F_Inverse_T);
	  
		   drag_lift_value -= (stress_fluid + fluid_pressure) * 
		     fe_face_values.normal_vector(q_point)* fe_face_values.JxW(q_point); 
		       
		     }
		 }
	 } // face integrals over the interface
       


     } // end cell
   
   
   std::cout << "Drag:    " << time << "   "  << drag_lift_value[0] << std::endl;
   std::cout << "Lift:    " << time << "   "  << drag_lift_value[1] << std::endl;
   std::cout << "Force z: " << time << "   "  << drag_lift_value[2] << std::endl;
}



// Alternative evaluation of drag and lift as domain integrals (Babuska-Miller
// trick, variationally consistent forces): 
// we test the discrete momentum equation of the FLUID with a finite element 
// function that is one on the entire wetted surface S (cylinder and 
// plate) and that vanishes in all other nodes. By partial integration
//
//   F = -int_S J sigma F^{-T} n_f ds = -[momentum residual of the fluid](phi_S).
//
// The time derivative and the ALE convection term must not be 
// neglected for non-stationary problems. Moreover, the solid equations do not enter: 
// the reaction force at the clamped edge equals the fluid force on the plate 
// only in the stationary case, because otherwise the plate's inertia contributes.
//
// The terms are the same as in assemble_system_rhs(), divided by the time step size. 
// Consequently, for theta < 1, viscous and convective parts are averaged over the 
// time interval, whereas the pressure is the implicit one.
template <int dim>
void FSI_ALE_Problem<dim>::compute_drag_lift_fluid_residual()
{
  const QGauss<dim> quadrature_formula (degree+2);
  FEValues<dim> fe_values (fe, quadrature_formula,
			   update_values | update_gradients | update_JxW_values);

  const unsigned int dofs_per_cell = fe.dofs_per_cell;
  const unsigned int n_q_points    = quadrature_formula.size();

  const FEValuesExtractors::Vector velocities (0);

  std::vector<types::global_dof_index> local_dof_indices (dofs_per_cell);
  std::vector<types::global_dof_index> face_dof_indices (fe.dofs_per_face);

  // Nodal values of phi_S (for drag and lift at the same time,
  // because each velocity dof belongs to one component only)
  Vector<double> phi_S (dof_handler.n_dofs());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->material_id() == 2)
      for (unsigned int face=0; face<GeometryInfo<dim>::faces_per_cell; ++face)
	{
	  const bool on_cylinder = (cell->face(face)->at_boundary() &&
				    (cell->face(face)->boundary_id() == 80 ||
				     cell->face(face)->boundary_id() == 81));
	  const bool on_interface = (!cell->face(face)->at_boundary() &&
				     cell->neighbor(face)->material_id() == 1);
	  if (on_cylinder || on_interface)
	    {
	      cell->face(face)->get_dof_indices (face_dof_indices);
	      for (unsigned int i=0; i<fe.dofs_per_face; ++i)
		if (fe.face_system_to_component_index(i).first < dim)
		  phi_S(face_dof_indices[i]) = 1.0;
	    }
	}

  // phi_S must be continuous on locally refined meshes
  AffineConstraints<double> hanging_node_constraints;
  DoFTools::make_hanging_node_constraints (dof_handler, hanging_node_constraints);
  hanging_node_constraints.close ();
  hanging_node_constraints.distribute (phi_S);

  std::vector<Vector<double> > 
    values (n_q_points, Vector<double> (dim+dim+dim+1)),
    old_values (n_q_points, Vector<double> (dim+dim+dim+1));
  std::vector<std::vector<Tensor<1,dim> > > 
    grads (n_q_points, std::vector<Tensor<1,dim> > (dim+dim+dim+1)),
    old_grads (n_q_points, std::vector<Tensor<1,dim> > (dim+dim+dim+1));

  Tensor<1,dim> drag_lift_value;

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->material_id() == 2)
      {
	cell->get_dof_indices (local_dof_indices);

	bool cell_contributes = false;
	for (unsigned int i=0; i<dofs_per_cell; ++i)
	  if (phi_S(local_dof_indices[i]) != 0.0)
	    cell_contributes = true;
	if (!cell_contributes)
	  continue;

	fe_values.reinit (cell);
	fe_values.get_function_values (solution, values);
	fe_values.get_function_gradients (solution, grads);
	fe_values.get_function_values (old_timestep_solution, old_values);
	fe_values.get_function_gradients (old_timestep_solution, old_grads);

	for (unsigned int q=0; q<n_q_points; ++q)
	  {
	    const Tensor<2,dim> pI     = ALE_Transformations::get_pI<dim> (q, values);
	    const Tensor<1,dim> v      = ALE_Transformations::get_v<dim> (q, values);
	    const Tensor<1,dim> u      = ALE_Transformations::get_u<dim> (q, values);
	    const Tensor<2,dim> grad_v = ALE_Transformations::get_grad_v<dim> (q, grads);
	    const Tensor<2,dim> F      = ALE_Transformations::get_F<dim> (q, grads);
	    const Tensor<2,dim> F_Inverse   = ALE_Transformations::get_F_Inverse<dim> (F);
	    const Tensor<2,dim> F_Inverse_T = ALE_Transformations::get_F_Inverse_T<dim> (F_Inverse);
	    const double        J      = ALE_Transformations::get_J<dim> (F);

	    const Tensor<1,dim> old_v      = ALE_Transformations::get_v<dim> (q, old_values);
	    const Tensor<1,dim> old_u      = ALE_Transformations::get_u<dim> (q, old_values);
	    const Tensor<2,dim> old_grad_v = ALE_Transformations::get_grad_v<dim> (q, old_grads);
	    const Tensor<2,dim> old_F      = ALE_Transformations::get_F<dim> (q, old_grads);
	    const Tensor<2,dim> old_F_Inverse   = ALE_Transformations::get_F_Inverse<dim> (old_F);
	    const Tensor<2,dim> old_F_Inverse_T = ALE_Transformations::get_F_Inverse_T<dim> (old_F_Inverse);
	    const double        old_J      = ALE_Transformations::get_J<dim> (old_F);

	    const Tensor<2,dim> stress 
	      = -J * pI * F_Inverse_T
	      + theta * J * NSE_in_ALE::get_stress_fluid_except_pressure_ALE<dim> 
	      (density_fluid, viscosity, grad_v, transpose(grad_v), 
	       F_Inverse, F_Inverse_T) * F_Inverse_T
	      + (1.0-theta) * old_J * NSE_in_ALE::get_stress_fluid_except_pressure_ALE<dim> 
	      (density_fluid, viscosity, old_grad_v, transpose(old_grad_v), 
	       old_F_Inverse, old_F_Inverse_T) * old_F_Inverse_T;

	    const Tensor<1,dim> inertia_and_convection 
	      = density_fluid * 
	      ((J + old_J)/2.0 * (v - old_v)/timestep
	       + theta * J * (grad_v * F_Inverse * v)
	       + (1.0-theta) * old_J * (old_grad_v * old_F_Inverse * old_v)
	       - J * (grad_v * F_Inverse * (u - old_u))/timestep);

	    for (unsigned int i=0; i<dofs_per_cell; ++i)
	      {
		const double weight = phi_S(local_dof_indices[i]);
		if (weight == 0.0)
		  continue;

		const unsigned int comp_i = fe.system_to_component_index(i).first;
		drag_lift_value[comp_i] 
		  -= weight * (inertia_and_convection * fe_values[velocities].value (i, q) +
			       scalar_product (stress, fe_values[velocities].gradient (i, q))
			       ) * fe_values.JxW(q);
	      }
	  }
      }

  std::cout << "Domain drag: " << time << "   " << drag_lift_value[0] << std::endl;
  std::cout << "Domain lift: " << time << "   " << drag_lift_value[1] << std::endl;
  std::cout << "Domain force z: " << time << "   " << drag_lift_value[2] << std::endl;
}


template <int dim>
void FSI_ALE_Problem<dim>::compute_minimal_J()
{
  QGauss<dim>   quadrature_formula(degree+2);
  FEValues<dim> fe_values (fe, quadrature_formula,
                           update_values    |
                           update_quadrature_points  |
                           update_JxW_values |
                           update_gradients);
  const unsigned int   n_q_points      = quadrature_formula.size();
  
  
  std::vector<std::vector<Tensor<1,dim> > > old_solution_grads (n_q_points, 
								std::vector<Tensor<1,dim> > (dim+dim+dim+1));
  
  double min_J= 1.0e+5;
  double J=1.0e+5;


  typename DoFHandler<dim>::active_cell_iterator
    cell = dof_handler.begin_active(),
    endc = dof_handler.end();
  
  
  for (; cell!=endc; ++cell)
    { 
      fe_values.reinit (cell);
            
      fe_values.get_function_gradients (solution, old_solution_grads);
      
      // INFO: changed from 0 to 2
      if (cell->material_id() == 2)
	{
	  for (unsigned int q=0; q<n_q_points; ++q)
	    {
	      const Tensor<2,dim> F = ALE_Transformations
		::get_F<dim> (q, old_solution_grads);
	      
	      J = ALE_Transformations::get_J<dim> (F);
	      if (J < min_J)
		min_J = J;
	      
	    }
	}
      
    }
  
  std::cout << "Min J: " << time << "   "  << min_J << std::endl;
}










// Here, we compute the four quantities of interest:
// the x and y-displacements of the structure, the drag, and the lift.
template<int dim>
void FSI_ALE_Problem<dim>::compute_functional_values()
{


  double x1,y1,z1,x2,y2,z2,y3;
  x1 = compute_point_value(Point<dim>(0.9, 0.2, 0.2), dim);
  y1 = compute_point_value(Point<dim>(0.9, 0.2, 0.2), dim+1);
  z1 = compute_point_value(Point<dim>(0.9, 0.2, 0.2), dim+2);
  
  x2 = compute_point_value(Point<dim>(0.9, 0.2, 0.3), dim);
  y2 = compute_point_value(Point<dim>(0.9, 0.2, 0.3), dim+1);
  z2 = compute_point_value(Point<dim>(0.9, 0.2, 0.3), dim+2);

  // Opposite side edge: same sign as y2 for bending, opposite sign for torsion
  y3 = compute_point_value(Point<dim>(0.9, 0.2, 0.1), dim+1);
  
  std::cout << "------------------" << std::endl;
  std::cout << "DisX1: " << time << "   " << x1 << std::endl;
  std::cout << "DisY1: " << time << "   " << y1 << std::endl;
  std::cout << "DisZ1: " << time << "   " << z1 << std::endl;
  std::cout << "------------------" << std::endl;
  std::cout << "DisX2: " << time << "   " << x2 << std::endl;
  std::cout << "DisY2: " << time << "   " << y2 << std::endl;
  std::cout << "DisZ2: " << time << "   " << z2 << std::endl;
  std::cout << "DisY3: " << time << "   " << y3 << std::endl;
  std::cout << "------------------" << std::endl;
  
  compute_drag_lift_fsi_fluid_tensor();
  compute_drag_lift_fluid_residual();

  std::cout << "------------------" << std::endl;
  compute_minimal_J();
  
  std::cout << std::endl;
}


template<int dim>
void FSI_ALE_Problem<dim>::refine_mesh()
{
  typename DoFHandler<dim>::active_cell_iterator
    cell = dof_handler.begin_active(),
    endc = dof_handler.end();
  
  for (; cell!=endc; ++cell)
    {

      for (unsigned int vertex=0;vertex < GeometryInfo<dim>::vertices_per_cell;++vertex)	   	 
	{
	  Tensor<1,dim> cell_vertex = (cell->vertex(vertex));
	  if (cell_vertex[0] >= 0.45 && cell_vertex[0] <= 0.9 && 
	      cell_vertex[1] >= 0.15 && cell_vertex[1] <= 0.26 &&
	      cell_vertex[2] >= 0.0 && cell_vertex[2] <= 0.41	   
	      ) 	  
	    {
	      cell->set_refine_flag();
	      break;
	    }
	}

    }


  BlockVector<double> tmp_solution;
  tmp_solution = solution;
  
  SolutionTransfer<dim, BlockVector<double> > solution_transfer (dof_handler);
  
  triangulation.prepare_coarsening_and_refinement();
  solution_transfer.prepare_for_coarsening_and_refinement(tmp_solution);
  
  triangulation.execute_coarsening_and_refinement ();
  setup_system ();
  
#if DEAL_II_VERSION_GTE(9,7,0)
  // The interface has changed in deal.II 9.7
  solution_transfer.interpolate(solution); 
#else
  solution_transfer.interpolate(tmp_solution, solution); 
#endif
}





// As usual, we have to call the run method. It handles
// the output stream to the terminal.
// Second, we define some output skip that is necessary 
// (and really useful) to avoid to much printing 
// of solutions. For large time dependent problems it is 
// sufficient to print only each tenth solution. 
// Third, we perform the time stepping scheme of 
// the solution process.
template <int dim>
void FSI_ALE_Problem<dim>::run () 
{ 
  // Definining test cases FSI1, FSI2, FSI3
  //test_case = "FSI1";
  test_case = "FSI2";
  //test_case = "FSI3";
  

  set_runtime_parameters ();
  setup_system();

  // refine once to apply manifold cylinder boundary
  //refine_mesh();

  std::cout << "\n==============================" 
	    << "====================================="  << std::endl;
  std::cout << "Parameters\n" 
	    << "==========\n"
	    << "Test case:         "   <<  test_case << "\n"
	    << "Density fluid:     "   <<  density_fluid << "\n"
	    << "Density structure: "   <<  density_structure << "\n"  
	    << "Viscosity fluid:   "   <<  viscosity << "\n"
	    << "alpha_u:           "   <<  alpha_u << "\n"
	    << "Lame coeff. mu:    "   <<  lame_coefficient_mu << "\n"
	    << std::endl;



  unsigned int refine_mesh_1st = 100000;
  unsigned int refine_mesh_2nd = 200000;
  unsigned int refine_mesh_3rd = 300000;
  unsigned int refine_mesh_4th = 400000;
  unsigned int refine_mesh_5th = 500000; 

  const unsigned int output_skip = 1;
  unsigned int refinement_cycle = 0;
  do
    { 
      std::cout << "Timestep " << timestep_number 
		<< " (" << time_stepping_scheme 
		<< ")" <<    ": " << time
		<< " (" << timestep << ")"
		<< "\n==============================" 
		<< "=====================================" 
		<< std::endl; 
      
      std::cout << std::endl;
      
      // Compute next time step
      old_timestep_solution = solution;
      // The equations are solved at the new time point t_n. Therefore, 
      // the time is updated before the inflow profile is evaluated.
      time += timestep;
      newton_iteration (time);   
	
      // Compute functional values: dx, dy, drag, lift
      std::cout << std::endl;
      compute_functional_values();
      
      // Write solutions 
      if ((timestep_number % output_skip == 0))
	output_results (timestep_number,solution);


      if (timestep_number  == refine_mesh_1st ||
	  timestep_number  == refine_mesh_2nd ||
	  timestep_number  == refine_mesh_3rd ||
	  timestep_number  == refine_mesh_4th ||
	  timestep_number  == refine_mesh_5th
	  )			      			      			     
	{
	  std::cout << "Refinement cycle " 
		    << refinement_cycle 
		    << "\n================== "
		    << std::endl;
	  
	  refine_mesh ();
	  ++refinement_cycle;		
	}
      
      
      
      ++timestep_number;

    }
  while (timestep_number <= max_no_timesteps);
  
  
}

// The main function looks almost the same
// as in all other deal.II tuturial steps. 
int main (int argc, char *argv[]) 
{
  // MPI is also needed for one process. MUMPS is parallelized with MPI, 
  // i.e., one thread per process.
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization (argc, argv, 1);

  // Only the first process prints to the screen
  if (dealii::Utilities::MPI::this_mpi_process (MPI_COMM_WORLD) != 0)
    std::cout.setstate (std::ios_base::failbit);

#ifdef FSI_USE_PETSC
  // Control parameters of MUMPS, can be changed on the command line:
  // ICNTL(14): additional workspace in percent. The zero diagonal blocks of the  
  //            biharmonic equations yield many delayed pivots, and the default fails.
  // ICNTL(7):  automatic choice of the ordering (deal.II: AMF, much more fill-in)
  for (const auto &option : {std::make_pair ("-mat_mumps_icntl_14", "100"),
			     std::make_pair ("-mat_mumps_icntl_7", "7")})
    {
      PetscBool is_set;
      PetscOptionsHasName (nullptr, nullptr, option.first, &is_set);
      if (!is_set)
	PetscOptionsSetValue (nullptr, option.first, option.second);
    }

  std::cout << "Linear solver: MUMPS via PETSc" << std::endl;
#else
  std::cout << "Linear solver: MUMPS via Trilinos (Amesos)" << std::endl;
#endif

  try
    {
      deallog.depth_console (0);

      FSI_ALE_Problem<3> flow_problem(1);
      flow_problem.run ();
    }
  catch (std::exception &exc)
    {
      std::cerr << std::endl << std::endl
                << "----------------------------------------------------"
                << std::endl;
      std::cerr << "Exception on processing: " << std::endl
                << exc.what() << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------"
                << std::endl;
      
      return 1;
    }
  catch (...) 
    {
      std::cerr << std::endl << std::endl
                << "----------------------------------------------------"
                << std::endl;
      std::cerr << "Unknown exception!" << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------"
                << std::endl;
      return 1;
    }

  return 0;
}




