#ifndef _Interface_H_
#define _Interface_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Wed Dec 30 11:31:30 2020


************************************************************************/

#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <amrexMesh.H>
#include <InterceptData.H>
#include <CFMask.H>

#ifndef FMM_ORDER
#define FMM_ORDER 3
#endif

namespace mycode
{

class Interface
{
public:

	Interface(const amrexMesh &, const std::string& name);

	virtual ~Interface();

	/**************************** functions *********************************/

	void ClearInterfaceData();
	void RemakeInterface(const amrexMesh &newmesh, const amrex::MultiFab &Psi);

	//! member functions common to all
	/////////////////////////////////////////////////////////////////////////

	void PhaseFieldBC();
	//! ghost fill and domain mirror of the first ng ghost layers only (ng <= psi.nGrow())
	void PhaseFieldBC(int ng);
	void Reinit();
	amrex::MultiFab &Psi() { return psi; }
	const amrex::MultiFab &Psi() const { return psi; }
	amrex::LayoutData<std::vector<InterceptData>> &getInterceptData() 
	{
		return intercept_data; 
	}
	
	const amrex::LayoutData<std::vector<InterceptData>> &getInterceptData() const 
	{ 
		return intercept_data; 
	}

	bool isAdvectLS() { return is_advect_ls; }

	//////////////////////////////////////////////////////////////////////////

	//! virtual functions to be implemented in derived classes
	//////////////////////////////////////////////////////////////////////////

	virtual void PrescribeLevelSetMotion(const amrex::Real& t) = 0;

	//! functions for prescribed level set
	virtual void ComputeLevelSetMotion(const amrex::Real& t, const amrex::Real& dt, int RKStage) = 0;
	virtual amrex::RealArray getOrigin() = 0;

	//! functions for advected levelset
	virtual void TubeIdentification() = 0;
	virtual void TubeAdvectLevelSet(const amrex::MultiFab &u, const amrex::MultiFab &v, const amrex::MultiFab &w, const amrex::Real &dt) = 0;

	virtual void ComputePsi() = 0;

	//////////////////////////////////////////////////////////////////////////

	//! member functions specific to prescribed level set
	//////////////////////////////////////////////////////////////////////////

	void SetXcp(const amrex::Real &x) { xcp = x; }
	void SetYcp(const amrex::Real &y) { ycp = y; }
	void SetZcp(const amrex::Real &z) { zcp = z; }
	void SetThetacp(const amrex::Real &t) { thetacp = t; }
	void SetDdt_xcp(const amrex::Real &u) { dxcpdt = u; }
	void SetDdt_ycp(const amrex::Real &v) { dycpdt = v; }
	void SetDdt_zcp(const amrex::Real &w) { dzcpdt = w; }
	void SetDdt_thetacp(const amrex::Real &w) { dthetacpdt = w; }
	void SetD2dt2_thetacp(const amrex::Real &w) { d2thetacpdt2 = w; }

	int &N_Intercept() { return N_intercepts; }
	const int& N_Intercept() const { return N_intercepts; }
	const amrex::Real &Xcp() { return xcp; }
	const amrex::Real &Ycp() { return ycp; }
	const amrex::Real &Zcp() { return zcp; }
	const amrex::Real &Thetacp() { return thetacp; }
	const amrex::Real &DTheta() { return dtheta; }
	const amrex::Real &ddt_xcp() { return dxcpdt; }
	const amrex::Real &ddt_ycp() { return dycpdt; }
	const amrex::Real &ddt_zcp() { return dzcpdt; }
	const amrex::Real &ddt_thetacp() { return dthetacpdt; }
	const amrex::Real &d2dt2_thetacp() { return d2thetacpdt2; }
	const amrex::Real &frequency() { return Freq; }

	//////////////////////////////////////////////////////////////////////////

	//! member functions specific to advected level set
	//////////////////////////////////////////////////////////////////////////

	void setLBeta(const amrex::Real &lb) { L_BETA = lb; }
	void setLGamma(const amrex::Real &lg) { L_GAMMA = lg; }

	amrex::iMultiFab &Mask() { return Mask_; }
	auto &Index() { return Index_; }
	int &TTube() { return TTube_; }
	int &NTube() { return NTube_; }

	amrex::Real ComputePhiFromPsi(const amrex::Real&);
	void ComputeVolume(bool intit = false);
	amrex::Real Volume() { return Volume_; }
	amrex::Real Volume_0() { return Volume0_; }
	amrex::Real Vol_Diff() { return Vol_Diff_; }
	amrex::Real Vol_Diff_0() { return Vol_Diff0_; }

	void setVolume(const amrex::Real &v) { Volume_ = v; }
	void setVolume0(const amrex::Real &v) { Volume0_ = v; }

	void ComputeVolume(const CFMask &cfmask, bool init = false);

	//////////////////////////////////////////////////////////////////////////

	const std::string &name() { return Name; }

	/****************************   data    *********************************/

	//! data specific to prescribed level set
	/// forces
	amrex::Real FPx, FPy, FVx, FVy, MomP_z, MomV_z;

	//! Fourier qty
	struct FourierQty
	{
		amrex::Real FPx, FPy, FVx, FVy, MomP_z, MomV_z;
	}Fourier;
	

	/************************************************************************/

protected:
	/**************************** functions *********************************/

	/****************************   data    *********************************/

	//! boxArray, geometry, dmap
	amrexMesh mesh_;

	//! name of interface to read from inputs
	std::string Name;

	//! is the fluid inside or outside of interface
	bool is_fluid_in;

	//! interface to be advected?
	bool is_advect_ls;

	//! data specific to prescribed level set
	/////////////////////////////////////////////////////////////////////////
	
	amrex::Real xcp, ycp, zcp, thetacp, dtheta;
	amrex::Real dxcpdt, dycpdt, dzcpdt, dthetacpdt, d2thetacpdt2;
	amrex::Real xcp0, ycp0, zcp0, dxcpdt0, dycpdt0, dzcpdt0;
	amrex::Real xc0, yc0, zc0;
	amrex::Real Amp, Freq;

	int nghost;

	/// the total number of cut cells
	int N_intercepts;
	int LAYERS = 12;
    int L_BETA_LAYERS = 6;
    int L_GAMMA_LAYERS = 11;
	amrex::MultiFab psi;
	amrex::LayoutData<std::vector<InterceptData> > intercept_data;

	//! flags related to DOF
	int DOF = 0;

	///////////////////////////////////////////////////////////////////////////

	//! data specific to advected level set
	///////////////////////////////////////////////////////////////////////////
	amrex::iMultiFab Mask_;
	amrex::LayoutData<std::vector<amrex::IntVect>> Index_;
	amrex::LayoutData<std::vector<amrex::Real>> Source;
	//! these are global no of cells to be advected and reinit
	//! for parallel ... need to identify from mask
	int TTube_, NTube_;
	int NTubes_global;

	//! Volume of interface
	amrex::Real Volume_, Volume0_, Vol_Diff_, Vol_Diff0_;

	//!
	amrex::Real L_BETA, L_GAMMA;

	//////////////////////////////////////////////////////////////////////////

	/**************************** LSReinit **********************************/

public:
	int getNumReintIter() { return LS_Iter; }

	amrex::Real getLSReinitTolerance() { return LS_REINIT_TOL; }

	bool is_use_fmm() { return use_FMM; }

private:
	/**************************** functions *********************************/

	void LSGammaIdentification();
	void LSSIdentification();
	void TubeComputeLevelSetRHS();
	void LSCIdentification();
	void LSSum();

	void AlgoimReinit();
	void LSReinit();
	//! LS_Reinit.split_box > 0: LSReinit on a layout of its own (docs/optimizations.md 4.14): the finest grids chopped to boxes of
	//! at most split_box cells, only the boxes with tube cells, distributed by tube-cell count; psi is copied in and back
	void LSReinitSplit();

	/****************************   data    *********************************/

	int LS_Iter, LS_MAXITER;
	int reinit_split_box_ = 0;   //! LS_Reinit.split_box (0: reinitialise on the grids of psi)
	amrex::Real LS_REINIT_TOL;

	bool use_FMM;

	//! fields
	amrex::iMultiFab LS_Gamma;
	amrex::iMultiFab LS_S; // 6 comp
	// amrex::iMultiFab LS_C; // 6 comp
	amrex::MultiFab LS_R, LS_Dealta, LS_Sum;
	amrex::MultiFab LS_Source; // 4 comp
	//! interface cells (LS_Gamma > 0) of each box; LS_Gamma is fixed during a reinitialisation
	amrex::LayoutData<std::vector<amrex::IntVect>> LS_GammaIndex_;

	/************************************************************************/

}; /*End class Interface */

} /*End namespace mycode */

#endif
