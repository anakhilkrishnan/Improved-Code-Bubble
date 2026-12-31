#ifndef _Interface_H_
#define _Interface_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Wed Dec 30 11:31:30 2020


************************************************************************/

#include <AMReX_GpuContainers.H>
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

	//! the cells of each box's tube (TubeIdentification), in the order the tube loops visit them; a device vector, so
	//! that Round 3 kernels can read it (R1-9)
	using CellList = amrex::Gpu::DeviceVector<amrex::IntVect>;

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
	amrex::LayoutData<CellList> Index_;
	amrex::LayoutData<amrex::Gpu::DeviceVector<amrex::Real>> Source;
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

	/**************************** functions *********************************/
	//! (public since 0058: NVIDIA's compiler does not allow a GPU kernel in a private member function)

	//! the tube cells' start values of a reinitialisation: sign, psi, interface directions and ratio (R1-9: was
	//! LSGammaIdentification, LSSIdentification and the source fill over whole boxes)
	void LSReinitStart();
	//! the right-hand side at every tube cell (LSCIdentification and LSSum are folded in)
	void TubeComputeLevelSetRHS();

	void AlgoimReinit();
	void LSReinit();
	//! LS_Reinit.split_box > 0: LSReinit on a layout of its own (docs/optimizations.md 4.14): the finest grids chopped to boxes of
	//! at most split_box cells, only the boxes with tube cells, distributed by tube-cell count; psi is copied in and back
	void LSReinitSplit();

private:
	/****************************   data    *********************************/

	int LS_Iter, LS_MAXITER;
	int reinit_split_box_ = 0;   //! LS_Reinit.split_box (0: reinitialise on the grids of psi)
	amrex::Real LS_REINIT_TOL;

	bool use_FMM;

	//! per tube cell of each box, in the order of Index_ (R1-9; until then whole-level fields: LS_Gamma, LS_S (6
	//! components), LS_R, LS_Dealta, LS_Sum and LS_Source (4 components), 84 bytes per cell of every level):
	//!   LS_Tube_: 5 values per cell, as blocks of n (n = the box's tube cells): the right-hand side, the sign and psi
	//!             at the start, psi at the start of the RK stage, the ratio r (LS_Source components 0, 1, 2, 3; LS_R)
	//!   LS_SMask_: the directions with a sign change (LS_S as bits; 0 away from the interface cells)
	enum LSTubeComp { LS_RHS = 0, LS_SGN = 1, LS_PSI0 = 2, LS_PSIS = 3, LS_RATIO = 4, LS_NCOMP = 5 };
	amrex::LayoutData<amrex::Gpu::DeviceVector<amrex::Real>> LS_Tube_;
	amrex::LayoutData<amrex::Gpu::DeviceVector<int>> LS_SMask_;

	/************************************************************************/

}; /*End class Interface */

} /*End namespace mycode */

#endif
