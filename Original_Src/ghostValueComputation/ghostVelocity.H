#ifndef _ghostVelocity_H_
#define _ghostVelocity_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Mon Jun 16 23:30:31 2025


************************************************************************/

#include <Eigen/Dense>

#include <AMReX_BoxArray.H>
#include <AMReX_Array4.H>
#include <InterceptData.H>

namespace mycode
{

class ghostVelocity
{
// public members
public:

// default constructor:
	ghostVelocity();

// destructor:
	~ghostVelocity();

/**************************** functions *********************************/

	void setInterfaceData
	(
		const InterceptData &idt,
		amrex::Array4<int const> const &pmask,
		amrex::Array4<amrex::Real> const &U,
		const amrex::BoxArray &grid,
		const amrex::Real *dx,
		const amrex::Real *prob_lo
	);

	void setOuterLayerData
	(
		int layer,
		const amrex::IntVect& cell,
		amrex::Array4<int const> const &pmask,
		amrex::Array4<amrex::Real> const &U,
		const amrex::Real *dx,
		const amrex::Real *prob_lo
	);

	void fillGhostVelocity
	(
		InterceptData &idt,
		amrex::Array4<int const> const& pmask,
		amrex::Array4<amrex::Real> const& U,
		const amrex::BoxArray& grid,
		const amrex::Real* dx,
		const amrex::Real* prob_lo,
		const amrex::Real &Mu
	);

	void fillOuterLayerVelocity
	(
		int layer,
		amrex::IntVect& cell,
		amrex::Array4<amrex::Real> const& U
	);

	int nConstraints() { return  nConstraints_; }
	int nInternal() { return  nInternal_; }
	int nTotal() { return  nTotal_; }

	Eigen::MatrixXd &AC() { return AC_; }
	Eigen::VectorXd &b() { return b_; }
	Eigen::VectorXd &d() { return d_; }

	Eigen::VectorXd &get_x() { return x_; }
	Eigen::VectorXd &get_y() { return y_; }
	Eigen::VectorXd &get_z() { return z_; }
	Eigen::VectorXd &get_wi() { return wi_; }
	Eigen::VectorXd &get_U() { return U_; }
	Eigen::VectorXd &get_V() { return V_; }
	Eigen::VectorXd &get_W() { return W_; }

	/************************************************************************/

	// private members
	private :
	/**************************** functions *********************************/

	void resetSystem();

	Eigen::Block<Eigen::MatrixXd> getAC_block(int startRow, int startCol, int nRows, int nCols)
	{
		return AC_.block(startRow, startCol, nRows, nCols);
	}

	Eigen::Block<Eigen::MatrixXd> getAC_block(int nRows, int nCols)
	{
		return AC_.topLeftCorner(nRows, nCols);
	}

	Eigen::VectorBlock<Eigen::VectorXd> getb_block(int startRow, int nRows)
	{
		return b_.segment(startRow, nRows);
	}

	Eigen::VectorBlock<Eigen::VectorXd> getb_block(int nRows)
	{
		return b_.head(nRows);
	}

	Eigen::VectorBlock<Eigen::VectorXd> getd_block(int startRow, int nRows)
	{
		return d_.segment(startRow, nRows);
	}

	Eigen::VectorBlock<Eigen::VectorXd> getd_block(int nRows)
	{
		return d_.head(nRows);
	}

	void computeLSQWeights(double& weights_, double dist_);

	void LSQParameters
	(
		int ni,
		const amrex::IntVect& cell1,
		const amrex::IntVect& cell,
		amrex::Array4<amrex::Real const> const &U, /// cc vel with 2 comp
		const amrex::Real *prob_lo,
		const amrex::Real *dx
	);

	void computeWeightedAvg
	(
		InterceptData &idt,
		amrex::Array4<amrex::Real> const& U
	);

	void shearFree_Vel_Fourth_Order
	(
		bool &sing,
		InterceptData &idata,
		amrex::Array4<amrex::Real> const &U,
		const amrex::Real &MU_0,
		const amrex::Real *deltax
	);

	void shearFree_Vel_Third_Order
	(
		bool &sing,
		InterceptData &idata,
		amrex::Array4<amrex::Real> const &U,
		const amrex::Real &MU_0,
		const amrex::Real *deltax
	);

	void shearFree_Vel_Second_Order
	(
		bool &sing,
		InterceptData &idata,
		amrex::Array4<amrex::Real> const &U,
		const amrex::Real &MU_0,
		const amrex::Real *deltax
	);

	void LS_Fourth_Order
	(
		bool &sing,
		const amrex::IntVect& cell,
		amrex::Array4<amrex::Real> const &U
	);

	void LS_Third_Order
	(
		bool &sing,
		const amrex::IntVect& cell,
		amrex::Array4<amrex::Real> const &U
	);

	void LS_Second_Order
	(
		bool &sing,
		const amrex::IntVect& cell,
		amrex::Array4<amrex::Real> const &U
	);

	/************************************************************************/

	/****************************   data    *********************************/

		const double exp_ = 0.0;

		int PORDER;
		int stencilSize_;
		int LAYERS;

		int nConstraints_;
		int nInternal_;
		int nTotal_;

		Eigen::VectorXd x_, y_, z_, wi_, U_, V_, W_;

		Eigen::MatrixXd AC_;
		Eigen::VectorXd b_, d_;

	/************************************************************************/

}; /*End class ghostVelocity */

} /*End namespace mycode */

#endif
