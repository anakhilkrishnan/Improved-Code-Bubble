#ifndef _incFSI_H_
#define _incFSI_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Mon Dec 21 16:40:52 2020


************************************************************************/

#include <cstdint>
#include <amrexMesh.H>
#include <AMReX_MultiFab.H>
#include <AMReX_LO_BCTYPES.H>
#include <functional>
#include <string>
#include <unordered_map>

#include <Interface.H>
#include <Cylinder.H>
// #include <Ellipse.H>
#include <Foil.H>
#include <Bubble.H>
#include <InterceptData.H>
#include <defs.H>
#include <Viscosity.H>

#include <PhysicalBCFill.H>
#include <BoundaryTable.H>
#include <FitStore.H>

#include <AMReX_AmrCore.H>

#include <GlobalVariables.H>

#include <ghostPressure.H>
#include <ghostVelocity.H>
#include <memory>
#include <vector>

namespace mycode
{

class incFSI : public amrex::AmrCore
{

public:
	incFSI();

	~incFSI();

	/**************************** functions *********************************/
	//! AMR related functions
    //! the virtual functions from AmrCore
    // Make a new level using provided BoxArray and DistributionMapping and
    // fill with interpolated coarse level data.
    // overrides the pure virtual function in AmrCore
    virtual void MakeNewLevelFromCoarse (int lev, amrex::Real time, const amrex::BoxArray& ba,
                                         const amrex::DistributionMapping& dm) override;

    // Remake an existing level using provided BoxArray and DistributionMapping and
    // fill with existing fine and coarse data.
    // overrides the pure virtual function in AmrCore
    virtual void RemakeLevel (int lev, amrex::Real time, const amrex::BoxArray& ba,
                              const amrex::DistributionMapping& dm) override;

    // Delete level data
    // overrides the pure virtual function in AmrCore
    virtual void ClearLevel (int lev) override;

    // Distribution of the boxes of a new/changed level over the ranks (AmrMesh hook).
    // With lb.weighted = 1 the finest level is balanced by an estimated cost per box
    // (cells + lb.band_weight x cells near the interface); otherwise AMReX's default.
    virtual amrex::DistributionMapping MakeDistributionMap (int lev, amrex::BoxArray const& ba) override;

    // Make a new level from scratch using provided BoxArray and DistributionMapping.
    // Only used during initialization.
    // overrides the pure virtual function in AmrCore
    virtual void MakeNewLevelFromScratch (int lev, amrex::Real time, const amrex::BoxArray& ba,
                                          const amrex::DistributionMapping& dm) override;

    // tag all cells for refinement
    // overrides the pure virtual function in AmrCore
    virtual void ErrorEst (int lev, amrex::TagBoxArray& tags, amrex::Real time, int ngrow) override;

	void Initialize();

	void Program();

	/// set Boundary functions
	void SetXVelBoundaryFunction(BoundaryFunc f);
	void SetXVelBoundaryFunction(int side, BoundaryFunc f);

	void SetYVelBoundaryFunction(BoundaryFunc f);
	void SetYVelBoundaryFunction(int side, BoundaryFunc f);

	void SetZVelBoundaryFunction(BoundaryFunc f);
	void SetZVelBoundaryFunction(int side, BoundaryFunc f);

	void SetPressureBoundaryFunction(BoundaryFunc f);
	void SetPressureBoundaryFunction(int side, BoundaryFunc f);

	void setInitXVel(FieldFunc f) { u_init = f; }
	void setInitYVel(FieldFunc f) { v_init = f; }
	void setInitZVel(FieldFunc f) { w_init = f; }
	void setInitPressure(FieldFunc f) { P_init = f; }

	/************************************************************************/

public:
	//! the solver's own functions. They were private until 0058; NVIDIA's compiler does not allow a GPU kernel in a private
	//! or protected member function. Not meant to be called from outside
	/**************************** functions *********************************/

	void AllocateMemory(int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm);

	void SetInitialFlowField(int lev);

	void GhostCellIdentification(int lev);

	void XVelBoundaryConditions(int lev, amrex::Real time, amrex::MultiFab& mf);

	void YVelBoundaryConditions(int lev, amrex::Real time, amrex::MultiFab& mf);

	void ZVelBoundaryConditions(int lev, amrex::Real time, amrex::MultiFab& mf);

	void PressureBoundaryConditions(int lev, amrex::Real time, amrex::MultiFab& mf);

	//! ngrow < 0: exchange all ghost cells of U (original); else only ngrow ghost cells
	void CollocatedVelBoundaryConditions(int lev, int ngrow = -1);

	void AMGPressurePoisson();

	void Scheme();

	void CopyNewToOld();

	void ComputeIntermediateVelocity(int lev);

	void ComputeCollocatedVelocityField(int lev);

	void ComputeStaggeredVelocityField(int lev);

	void ComputeFinalVelocityField(int lev);

	void ComputeCutFaceVel(int lev);

	void CopyFRKVariables();

	void RK2Avg();
	void RK2Avg_Psi(amrex::MultiFab&, const amrex::MultiFab&);
	void CopyFRKPsi(amrex::MultiFab &, const amrex::MultiFab &);

	bool IsSteady();

	void ComputeDt();

	amrex::Box get_valid_face_box(int lev, const amrex::Box& bx_i, int dir);

	void setBCs(BCArray &bcarr, const char *s);
	void setIntBCs(std::vector<amrex::LinOpBCType>& intbc, const char *s);

	bool Ok();

	//! for vorticity based tagging
	void ComputeVorticity(int lev);

	//! vol integral of KE of the fluid domain
	amrex::Real ComputeVolIntegralKE();

	void FillPatchAroundBox();
	void FillPatchAroundBox_vel();
	void FillPatchAroundBox_Pressure();

	//! added for cleaner and readable scheme
	void MoveInterface(int RKStage);
	void AvgDownVelocity();

	///////////////////// interface related functions ////////////////////////

    void MakeInterface ( int lev,  const amrex::BoxArray& ba, const amrex::DistributionMapping& dm );
    void RemakeInterface ( int lev, amrex::Real time, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm );
    void MakeNewLevelFromCoarse_interface (int lev, amrex::Real time, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm);
    void AllocateMemoryInterface(int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm);
	void createInterface(std::vector<std::unique_ptr<Interface>> &, const amrexMesh &);

	void PMaskBC(int lev);

	void ComputeVolume(bool);

	void SetInterfacePressureVel(int lev);

	void FillInGhost(int lev);
	// void FillInGhostCLS(int lev);

	void FillInVelocityComponents(int lev);
	// void FillInVelocityComponents_Outer(int lev);

	void ComputeForces(int RKStage);

	void ComputeForcesAndFourier(int RKStage);

	//! for axisymmetric fourier
	void SortInterface();

	// void ComputeBubbleDetails(double &Sigma_n, double &Sigma_t);
	void ComputeBubbleDetails();

	void ComputeMasks(int lev);
	void ComputeNodalMask(int lev, amrex::iMultiFab &ndmask_);

	// void CycleAverage();

	////////////////////////// Input-Output //////////////////////////////////

	void Derive();

	void WriteFile_cc();
	void WriteFile();

	void WriteInterface();

	void ErrorInterface();
	//! ghost.cut_fit_cache = 3: P_comp, U_comp, V_comp, W_comp of the cut cells from their latest fits
	void measureCutFits(int lev);

	void WriteWallAxis();

	void WriteDataFile();

	void ErrorFile();

	//! Restart
	void WriteCheckpointFile(const std::string &file);

	void ReadCheckpointFile();

	void ChkFile(const std::string &dir);

	/// only for debugging purpose
	// void writeMultiFab(const std::string &filename, const amrex::MultiFab &, const amrex::Vector<std::string> &);

	/// for proper output
	void setInterfaceZero(int lev, amrex::MultiFab &);

	void checkWriteLog();

	//! spherical harmonic modal analysis
	void SpHModalAnalysis();

	//////////////////////////////////////////////////////////////////////////

	/************************************************************************/

	//! functions with kernels in them, which the CUDA compiler wants public
	//! the level's grids as a mask, 1 where they cover a cell (data: grid_cover_). always: also with ghost.grid_cover = 0
	const amrex::iMultiFab *gridCover(int lev, bool always = false);
	//! R1-1: give every outer-layer cell of the new geometry its pattern's fit, computing the fits of new patterns
	void assignOuterFitPatterns(int lev);
	//! ghost.cut_fit_cache = 3: the cut cells of an interface with their fits, made at the first call for a geometry
	CutFits &cutFits(int lev, int isolid, bool want_p);

private:
	/****************************   data    *********************************/

	/// run parameters
	amrex::Real dt, Time, FinalTime;
	amrex::Real dt_diff, dt_adv;
	int Iter, PlotInt, PlotInt_I, MaxIter;
	bool Projection;

	bool StopAtSteady = false;
	bool Steady = false;
	amrex::Real SteadyDeviation;
	amrex::Real SteadyTol = 1e-5;
	amrex::Real MaxU;

	int RKOrder = 2;

	///
	int Nghost;

	bool write_cc = false;

	int last_plt = -1, last_chk = -1;	//!< step of the last plot file and checkpoint; -1: none yet

	amrex::Real cfl_adv = 0.2, cfl_diff = 0.1;

	amrex::Real t_new, t_old;

	/// after how many steps to do regrid
    int regrid_int = 2;
    bool tag_vort = true;
    bool tag_region = false;
    bool tag_region_init = false;
    bool tag_interface = false;
	int N_TAG_LAYERS = -1;
	int N_tag_regions;
	amrex::Vector<std::string> tag_region_name;
    amrex::Vector<amrex::Real> tag_region_lo, tag_region_hi;
    amrex::Vector<amrex::BoxList> boxlist;

	/// field variables
	amrex::Vector<amrex::MultiFab> u, v, w, U, Pressure, RHS;
	amrex::Vector<amrex::MultiFab> uold, vold, wold, Pstar;
	amrex::Vector<amrex::MultiFab> Umag, UmagOld;
	amrex::Vector<amrex::MultiFab> Vorticity, MagVort;

	amrex::Vector<amrex::MultiFab> FRK_u, FRK_v, FRK_w, FRK_P;
	amrex::Vector<amrex::Vector<amrex::MultiFab>> FRK_Psi; // only if Advect level set

	/// properties
	amrex::Real Mu;
	// Viscosity visc_; // variable viscosity
	amrex::Real Polytropic_Index = 1.4;
	amrex::Real SIGMA = 1.450000000000e-01;
	amrex::Real lambda = 1.0;

	/// BCs
	/// on low faces (left and bottom)
	BCArray lobc_u;
	BCArray lobc_v;
	BCArray lobc_w;
	BCArray lobc_p;

	/// on hi faces (right and top)
	BCArray hibc_u;
	BCArray hibc_v;
	BCArray hibc_w;
	BCArray hibc_p;

	/// interface boundary conditions
	std::vector<amrex::LinOpBCType> p_int_bc;
	std::vector<amrex::LinOpBCType> u_int_bc;
	std::vector<amrex::LinOpBCType> v_int_bc;
	std::vector<amrex::LinOpBCType> w_int_bc;

	/// Boundary condition function
	amrex::Array<BoundaryFunc, 2*AMREX_SPACEDIM> u_bcf;
	amrex::Array<BoundaryFunc, 2*AMREX_SPACEDIM> v_bcf;
	amrex::Array<BoundaryFunc, 2*AMREX_SPACEDIM> w_bcf;
	amrex::Array<BoundaryFunc, 2*AMREX_SPACEDIM> p_bcf;

	//! the values of the boundary functions on the domain faces, per level and field, kept while time and grid stay the same
	//! (BoundaryTable.H); BF_COLL_*: the velocity components at the cell centres
	enum BoundaryField { BF_XVEL, BF_YVEL, BF_ZVEL, BF_PRESSURE, BF_COLL_U, BF_COLL_V, BF_COLL_W, BF_COUNT };
	std::vector<std::array<BoundaryTable, BF_COUNT>> bc_tables_;
	BoundaryTable &boundaryTable(int lev, BoundaryField field);
	void clearBoundaryTables();

	/// initial conditions
	FieldFunc u_init, v_init, w_init, P_init;

	/// poisson info
	int poisson_iter;
	amrex::Long system_size;
	amrex::Real poisson_tol;

	char *s, *s1;

	//! for using face_div_free mapper we need this
	PhysicalBCFill physbc_fill_u;
	PhysicalBCFill physbc_fill_v;
	PhysicalBCFill physbc_fill_w;
	
	bool use_linear_mapper = false;

	///////////////////////// interface related data /////////////////////////

	//! collection of interfaces
    int N_IF = 0;
    amrex::Vector<std::string> IF_names;
    amrex::Vector<std::string> IF_types;
	amrex::Vector<std::vector<std::unique_ptr<Interface>>> interfaces;
	bool movingInterface = true;

	/// masks
	amrex::Vector<amrex::iMultiFab> PMask, UMask, VMask, WMask, PMaskTemp;
	amrex::Vector<amrex::LayoutData< std::vector<std::vector<amrex::IntVect> > > > Index_Additional_Layers_LD;

	//! A4 outer-layer fit cache (ghost.outer_fit_cache; docs/design_outer_fit_cache.md)
	//! R1-1 (ghost.outer_fit_patterns): the fit of an outer-layer cell depends only on its stencil pattern (which
	//! neighbours are used), when the offsets are exact (incFSI::outerFitOffsetsExact). One entry per pattern on
	//! each rank (docs/r1-1-outer-fit-pattern-reuse.md). R1-1c: an entry not used in the latest
	//! ghost.outer_fit_pattern_keep assignments is dropped (recomputed, identically, if its pattern returns)
	struct OuterFitPattern
	{
		Shared<std::uint16_t> cells;      //! R1-1b: stencil cells as indices t of the (2r+1)^3 block around the cell
		                                  //! (x fastest), in collection order (applyLayerFit in FitStore.H)
		Shared<double> w9;                //! R1-1b: the 9N weights point by point, w9[9 i + 3 a + comp]
		long used = 0;                    //! R1-1c: the latest assignment (outer_fit_patterns_gen_) that used it
		bool deficient = false;           //! its cells do not determine a quadratic (ghostVelocity::outerFitDeficient)
	};
	struct OuterFitEntry
	{
		std::vector<amrex::IntVect> pts; //! stencil cells in collection order
		std::vector<double> w;           //! 9N weights (see ghostVelocity::applyCachedFit)
		bool valid = false;
		bool remote = false;             //! ghost.outer_fit_remote: the weights stay on the helper rank
		const OuterFitPattern *pat = nullptr; //! R1-1: weights and offsets of this cell's pattern (pts and w unused)
	};
	std::unordered_map<std::string, OuterFitPattern> outer_fit_patterns_; //! R1-1: pattern bits -> fit
	long outer_fit_patterns_new_ = 0;  //! R1-1: patterns added in the latest geometry (summed over ranks)
	long outer_fit_patterns_gen_ = 0;  //! R1-1c: number of assignOuterFitPatterns calls so far
	long outer_fit_patterns_evicted_ = 0; //! R1-1c: patterns dropped after the latest assignment
	//! R1-1: true if every stencil offset on level lev is an exact integer (dx a power of two, prob_lo a multiple of dx/2)
	bool outerFitOffsetsExact(int lev) const;
	std::vector<std::vector<std::vector<OuterFitEntry>>> outer_fit_cache_; //! [local box][layer][cell]
	//! Round 3, GPU step 4 (FitStore.H; docs/r3-gpu-port.md, section 7): the same cells with their patterns as one flat list,
	//! for the geometry of outer_fit_cache_; and the cut cells' fits in reduced form, per level and interface
	LayerFits layer_fits_;
	std::vector<std::vector<CutFits>> cut_fits_;
	std::vector<BlockOffsets> offsets_U_, offsets_P_;   //! per level
	Shared<double> fit_basis_;                          //! cutfit::Tables::f where kernels can read it
	amrex::Vector<long> geom_epoch_;   //! incremented by GhostCellIdentification(lev)
	long outer_fit_cache_epoch_ = -1;
	int outer_fit_cache_lev_ = -1;
	//! ghost.outer_fit_distribute = 1: compute the A4 weights of a new geometry on all ranks (balanced),
	//! not only on the box owners (docs/design_fit_distribute.md). Returns the number of fits distributed.
	long distributeOuterFitWeights(int lev, bool verify, bool remote = false);
	//! R1-1 measurement (ghost.outer_fit_pattern_stats = 1, default 0; no effect on results): count the outer-layer
	//! cells of a new geometry, their distinct stencil patterns, and the patterns this rank has seen before
	void OuterFitPatternStats(int lev);
	//! ghost.outer_fit_remote = 1 (with the distribution): the helpers keep the outer-layer weights and evaluate the fits
	//! layer by layer; per layer the owner sends the velocities of the distinct stencil cells (docs/design_outer_fit_remote.md)
	struct OuterRemoteTask { std::vector<double> w; std::vector<int> idx; };
	std::vector<std::vector<std::vector<OuterRemoteTask>>> or_tasks_;   //! helper: [layer][source rank] tasks in arrival order
	std::vector<std::vector<int>> or_nval_;                             //! helper: [layer][source rank] distinct stencil cells
	std::vector<std::vector<std::vector<std::pair<int, amrex::IntVect>>>> or_send_; //! owner: [layer][helper] (local box, stencil cell)
	std::vector<std::vector<std::vector<std::pair<int, amrex::IntVect>>>> or_recv_; //! owner: [layer][helper] (local box, layer cell)
	long or_epoch_ = -1;
	int or_lev_ = -1;
	void remoteEvalOuterLayer(int lev, int layer);
	long fit_dist_last_ = 0, fit_dist_max_ = 0;   //! fits of the last distribution: total, max per helper rank
	double fit_dist_verify_ = 0.0;                //! verify mode: max |w_distributed - w_owner|
	//! ghost.cut_fit_distribute = 1: compute the A5/A6 cut-cell weights of a new geometry on all ranks
	//! (docs/design_cut_fit_distribute.md). Returns the number of cut cells distributed.
	long distributeCutFitWeights(int lev, bool verify);
	//! ghost.cut_fit_remote = 1: helpers keep the cut-cell weights (docs/design_cut_fit_remote.md); per pass the owners send the
	//! right-hand sides of their remote fits (which = 0: velocity, 1: pressure) and receive the solution coefficients
	void remoteEvalCutFits(int lev, int which);
	struct CutRemoteEntry
	{
		std::vector<double> vw, pw; int nv = 0, np = 0;
		std::shared_ptr<CutFitFactors> vf, pf;   //! R1-3b (ghost.cut_fit_cache = 2): factors instead of weights
	};
	std::vector<std::vector<CutRemoteEntry>> cut_remote_store_;   //! helper side: [source rank][slot]
	std::vector<int> cut_remote_next_;                            //! owner side: next slot per helper rank
	long cut_remote_epoch_ = -1;
	int cut_remote_lev_ = -1;
	//! 1 where grids[lev] covers the cell, on PMask[lev]'s layout including its ghost cells; rebuilt when the grids or the
	//! layout change. Replaces BoxArray::contains in the cut-cell stencil search (ghost.grid_cover, default 1; bit-identical).
	//! Returns nullptr when switched off.
	amrex::Vector<std::unique_ptr<amrex::iMultiFab>> grid_cover_;
	amrex::Vector<amrex::BoxArray> grid_cover_ba_;
	//amrex::LayoutData< std::array<std::vector<amrex::IntVect>, 12> > Index_Additional_Layers_LD;
	int LAYERS = 15;

	//! cost-weighted load balancing of the finest level (see MakeDistributionMap)
	int lb_weighted = 0;          // lb.weighted
	amrex::Real lb_band_weight = 40.0; // lb.band_weight: cost of a near-interface cell / regular cell
	int lb_band_cells = -1;       // lb.band_cells: band half-width in fine cells (default LAYERS + stencil + 1)
	std::string lb_method = "sfc"; // lb.method: sfc | knapsack
	int lb_verbose = 0;           // lb.verbose: log the estimated efficiencies
	int lb_memory_order = 1;      // lb.memory_order: 1 = AMReX default (rank order by memory in use), 0 = curve order (reproducible)
	//amrex::iMultiFab Indicator;

	bool PInt_LS = true;

	bool CUBIC_SOLVE = true;
	int stencil_ = 4;
	int PORDER = 4;

	//!Restart
	bool Restart = false;
	std::string chk_file;
	int chk_int;

	//! Number of processes allowed to perform I/O simultaneously
	//! these many no of files will be created in 1 plt000.. directory
	int N_out_files = 4;

	//! flag to compute Fourier qty
	bool computeFourier = false;
	int M = 100;
	// std::vector<std::vector<amrex::Real>> XSol, YSol, PSol, RSol;
	// double *XSol, *YSol, *PSol, *FxpSol, *FxvSol, *FypSol, *FyvSol, *MzpSol, *MzvSol;
	// double *X_Av, *Y_Av, *P_Av, *Fxp_Av, *Fxv_Av, *Fyp_Av, *Fyv_Av, *Mzp_Av, *Mzv_Av;
	int Total_Samples = 0;

	//! define a struct of required data so that the sorting can be efficient
	// struct cut_face_data
	// {
	// 	amrex::Real x_loc,
	// 				y_loc,
	// 				nx_loc,
	// 				ny_loc,
	// 				p_loc,
	// 				kappa_loc,
	// 				shear_loc,
	// 				norm_stress_loc,
	// 				gamma_dot_loc,
	// 				len_loc;
	// };

	// std::vector<std::vector<cut_face_data>> cfdata_global_perInt;

	//! Pressure value on interface
	std::vector<amrex::Real> P_interface0, P_interface;

	//! Error interface
	amrex::Real Max_P_Comp, Max_Vel_Comp;

	//! Error check with Rayleigh-Plasset
	bool ErrorCheck = false;
	//! B9: the values written to Data.dat start at zero. Data.dat is written before ErrorFile computes them, so the
	//! first row printed uninitialized memory; it now prints zeros (later rows still show the previous step's values)
	amrex::Real PB_0, PB = 0.0, R_o0, R_i0, p_inf, R_i = 0.0, R_o = 0.0;
	amrex::Real P_Max_Error = 0.0, P_L2_Error = 0.0, U_Max_Error = 0.0, U_L2_Error = 0.0,
	            V_Max_Error = 0.0, V_L2_Error = 0.0, W_Max_Error = 0.0, W_L2_Error = 0.0;
	//! how far ErrorFile has solved the Rayleigh-Plesset equation in this run: the time, the radius and its rate, and
	//! the outer radius in the last stage. The first call of a run starts at t = 0, later calls go on from here.
	//! Not in the checkpoints: a restart solves from t = 0 once
	amrex::Real RP_t = 0.0, RP_R = 0.0, RP_y = 0.0, RP_R_outer = 0.0;

	//! time varying pressure condition on drop
	//! default values zeros => const pressure
	amrex::Real drop_P0_dp = 0.0, drop_P0_freq = 0.0;

	//! option to regularize the curvature
	bool do_curvature_regularization = false;

	//! spherical modal analysis
	bool do_sph_modal_analysis = false;   // do modal analysis?
	int sph_l;                            // number of modes
	int write_modes_i = 10;               // write modes to file after every 'write_modes_i' iterations
	bool sph_serial = false;              // R1-10: sph_method = serial (gather all points on one rank, pivoted QR there)
	bool sph_dump_points = false;         // R1-10 check option: write each call's points to Output/modes/<name>_points_<step>.bin

	//! qty at wall
	// struct wall_qty
	// {
	// 	amrex::Real s_n, s_t, Vor_Wall, Visc_Wall;
	// };

	// amrex::LayoutData<std::vector<wall_qty>> WallQty_;

	// struct BubbleDetailQty
	// {
	// 	amrex::Real Rad_mean, 
	// 	            MAX_Rad, 
	// 				MIN_Rad, 
	// 				Rad_dev, 
	// 				Xc, Xu, Xd, 
	// 				Vu, Vd, 
	// 				Curvature_u, 
	// 				Curvature_d;
	// };

	struct BubbleDetailQty
	{
		amrex::Real Rad_mean, 
		            MAX_Rad, 
					MIN_Rad, 
					Rad_dev, 
					Xc, Yc, Zc;

	};
	std::vector<BubbleDetailQty> BubbleDetails_;


	////////////////////////// for cycle average /////////////////////////////

	bool do_cycle_avg = false;
	amrex::Real dt_curr, dt_next;
	// amrex::Real Time_init, Time_final, Time_period;

	// amrex::Real Av_FPx, Av_FPy, Av_FVx, Av_FVy, Av_MomPz, Av_MomVz;
	// amrex::Real Av_Power_FxP, Av_Power_FyP, Av_Power_FxV, Av_Power_FyV;
	// amrex::Real Av_Power_MzP, Av_Power_MzV;
	// amrex::Real Av_dxdt, Av_dydt, Av_Dissipation;

	/************************************************************************/

	ghostPressure ghost_P;
	ghostVelocity ghost_U;

	//! Round 3, OpenMP step 2 (docs/r3-openmp.md, section 9): the fit objects hold per-fit scratch (matrices, the
	//! stencil of the fit in hand) and counters, so each thread needs its own. Thread 0 uses ghost_U and ghost_P,
	//! thread t > 0 uses ghost_U_thr_[t - 1] and ghost_P_thr_[t - 1]: copies of them, made by prepareFitThreads()
	//! outside threaded regions (a copy carries the settings read from the inputs). Empty without OpenMP.
	std::vector<std::unique_ptr<ghostVelocity>> ghost_U_thr_;
	std::vector<std::unique_ptr<ghostPressure>> ghost_P_thr_;
	//! makes the copies (once per thread count), gives them ghost_U's and ghost_P's cache settings and zero counters;
	//! returns the number of threads a threaded fit loop will use
	int prepareFitThreads();
	//! after a threaded loop: adds the copies' counters to ghost_U's and ghost_P's and zeroes them (integer sums
	//! and a maximum: the same totals in any order)
	void gatherFitThreadCounters();
	//! ghost.singular_check = 1 (docs/singular-fits.md): after the first pass over a new geometry, lists every cut cell
	//! whose fit has an order below PORDER in recursive_order_drop.dat (which = 0: velocity, 1: pressure)
	void reportOrderDrops(int lev, int which);
	//! the same file, one line: how many outer-layer cells lie so that their stencil does not determine the quadratic.
	//! Those fits are as before (one of many solutions is taken); they are only counted
	void reportOuterDeficient(int lev, long n);
	long drop_epoch_[3] = {-1, -1, -1};       //! geometry already reported: velocity, pressure, outer layers
	int drop_lev_[3] = {-1, -1, -1};
	long drop_total_[2] = {0, 0};             //! drops so far in this run: velocity, pressure
	long outer_deficient_cells_ = 0;          //! this rank's count for the latest geometry
	ghostVelocity &ghostUOf(int t) { return t == 0 ? ghost_U : *ghost_U_thr_[t - 1]; }
	ghostPressure &ghostPOf(int t) { return t == 0 ? ghost_P : *ghost_P_thr_[t - 1]; }

}; /*End class incFSI */

} /*End namespace mycode */

#endif
