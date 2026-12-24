module chemistry_manager
  !
  ! The module controls the set of chemical and physical transformations
  ! in SILAM. Its task is to initialise the chemico-physical modules, collect
  ! their input needs and then dispatch the transformations during the simulations
  ! At present, SILAM has several independent transformation lines:
  ! - chemical and radioactive
  ! - aerosol dynamics
  ! - deposition
  ! These lines are parallel to each other, i.e., each of them can be defined independently
  ! from the other lines. Some compatibility limitations exist but made as small as possible.
  !
  ! Code owners: Mikhail Sofiev, Julius Vira, Marje Prank, email <firstname>.<lastname>@fmi.fi
  !
  ! Units: SI
  !
  ! Code: ANSI FORTRAN-90 (or close to it)
  !

  use source_terms_general
  use optical_density
  use depositions
  use chem_dep_passive
  use chem_dep_pollen
  use chem_dep_sulphur_dmat
  use chem_dep_acid_basic
  use chem_dep_cbm5_SOA
  use chem_dep_cbm5_strato_SOA
  use chem_dep_cbm7_SOA
  use chem_dep_cbm7_strato_SOA
  use chem_dep_radioactive
  use aer_dyn_basic
  use aer_dyn_simple
  use photolysis
  use aer_dyn_middle_atmosph
  use aer_dyn_VBS
  use ini_boundary_conditions
  
  use, intrinsic :: iso_c_binding, only : c_ptr, c_null_ptr, c_float, c_double, c_int32_t, c_int64_t, c_intptr_t, &
                                         & c_loc, c_f_pointer, c_associated
  !$use omp_lib

  implicit none

  private


!!#define DUMP
!!#define FORCING_TOP

#ifdef DEBUG_TRANSFORMATIONS
  logical, private :: if_OMP_chemistry = .false.
#warning "'if_OMP_chemistry = .false. " 
#else
  logical, private :: if_OMP_chemistry = .true.
#endif

  
  !
  ! Public functions 
  !
  public global_chemical_init
  public add_transformation_input_needs   ! for general transofrmations
  public transform_maps
  public transform_lagrangian_part
  public transform_deposited
  public make_wet_deposition_lagr

  public set_chemistry_rules     ! for Global chemical rules
  public set_missing
  public set_low_mass_threshold
  public fu_mass_lagrangian_particle
  public fu_number_of_lagr_particles
  public init_chemicalRunSetup
  public fu_low_mass_threshold
  public fu_aerosol_rules
  public fu_deposition_rules
  public fu_chemRunSetup
  public fu_optical_rules
  public point_low_mass_thresholds
  public fu_low_mass_thres_defined
  public get_tla_chemistry
  public fu_ccol_resident            ! transform_maps runs on the device maps (GPU column chemistry)
  public ccol_optical_column_depth   ! the optical column depth on the GPU (or checked against the CPU)
  ! Private functions
  !
  private init_chemisryStuff
  private set_chemrules_missing
  private fu_low_mass_thresholds
  private fu_compute_thresh_for_release
  private fu_lagr_part_mass_for_release

  ! Interface for the generic functions

  interface set_missing
     module procedure set_chemrules_missing
  end interface

  interface fu_low_mass_threshold
    module procedure fu_low_mass_thresholds
  end interface
  
  !-----------------------------------------------------------------------
  !
  ! Maximum number of transformations used in one run
  !
  integer, private, parameter :: max_transformations = 32
  integer, parameter, public :: max_aux_cocktails = 10

  ! Couple more parameters
  integer, private, parameter :: LowMassThreshUseEmission = 11000 ! From emission
  integer, private, parameter :: LowMassThreshUseDefault  = 11001 ! from Chemicals
  integer, private, parameter :: LowMassThreshUseConst = 11002 ! one_size_fits_all
  real, public, parameter :: fLowMassThreshConstant = 1e-20

  !
  ! GPU column chemistry (silam-gpu adv/chemcol.mojo): pass 1 (photolysis, DMAT, CB5 packing), the CB5
  ! solver and pass 2 (CB5 unpacking, SIMPLE + VBS, mass check, 2018 scavenging) of transform_maps on the
  ! device. SILAM_GPU_CHEMCOL=1: run there; =check: run both and compare. Needs the shared GPU CB5 solver.
  !
  integer, private, save :: ccol_state = 0        ! 0 undecided, 1 run, 2 check, -1 off
  integer, private, save :: ccol_ocd_state = 0    ! optical column depth: 0 undecided, 1 GPU, -1 CPU
  type(c_ptr), private, save :: ccol_cs = c_null_ptr
  logical, private, save :: ccol_dev_init = .false.
  integer, private, save :: ccol_nsp, ccol_nz, ccol_ncol, ccol_nmet, ccol_nsl, ccol_nvar, ccol_nph
  real, private, save :: ccol_m2m
  real(c_float), private, pointer, save :: ccol_met(:,:,:) => null(), ccol_colf(:,:) => null(), &
       & ccol_vol(:,:) => null(), ccol_att(:,:) => null(), ccol_wd(:,:) => null(), ccol_hst(:,:) => null()
  integer(c_int32_t), private, pointer, save :: ccol_cv(:) => null(), ccol_err(:) => null()
  real(c_double), private, pointer, save :: ccol_gsum(:) => null()
  ! check mode: the GPU results of pass 1 and the host state before pass 2
  real, private, dimension(:,:), allocatable, save :: ccg_conc, ccg_fix, ccg_met, ccg_photo, ccg_att, ccg_wd0
  real, private, dimension(:), allocatable, save :: ccg_hst, ccg_vol, ccg_map, ccg_sl, ccg_garb0
  ! Meteo columns of the column chemistry built on the GPU (SILAM_GPU_CMET=0 CPU, check):
  ! -1 undecided, 0 CPU, 1 GPU, 2 both and compare. Quantities: n3 meteo 3D, nd dispersion 3D, n2 host.
  integer, private, save :: cmet_mode = -1, cmet_n3 = 0, cmet_nd = 0, cmet_n2 = 0, cmet_nhc = 1, cmet_nvc = 1
  integer, private, dimension(:), allocatable, save :: cmet_iq
  real(kind=8), dimension(12), private, save :: cmet_key = -1.
  real(c_float), private, dimension(:), allocatable, target, save :: cmet_g, cmet_d, cmet_wv, cmet_v2

  interface
    function c_ccol_create(hs, cbh, ncol, nz, nsp, nmet, nsl, nip, ip, nfp, fp, nft, ft) &
           & bind(C, name='ccol_create') result(r)
      import :: c_ptr, c_int32_t, c_int64_t
      type(c_ptr), value :: hs, cbh, ip, fp, ft
      integer(c_int64_t), value :: ncol, nft
      integer(c_int32_t), value :: nz, nsp, nmet, nsl, nip, nfp
      integer(c_int64_t) :: r
    end function c_ccol_create
    function c_ccol_host_ptr(cs, which) bind(C, name='ccol_host_ptr') result(p)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: cs
      integer(c_int32_t), value :: which
      type(c_ptr) :: p
    end function c_ccol_host_ptr
    function c_cmet_setup(hs, cs, n3, nd, n2, nhc, nvc, q, wh) bind(C, name='cmet_setup') result(r)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: hs, cs, q, wh
      integer(c_int32_t), value :: n3, nd, n2, nhc, nvc
      integer(c_int32_t) :: r
    end function c_cmet_setup
    function c_cmet_put(hs, cs, which, src) bind(C, name='cmet_put') result(r)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: hs, cs, src
      integer(c_int32_t), value :: which
      integer(c_int32_t) :: r
    end function c_cmet_put
    function c_cmet_run(hs, cs, wpm, wpd) bind(C, name='cmet_run') result(r)
      import :: c_ptr, c_int32_t, c_float
      type(c_ptr), value :: hs, cs
      real(c_float), value :: wpm, wpd
      integer(c_int32_t) :: r
    end function c_cmet_run
    function c_cmet_get(hs, cs, dst) bind(C, name='cmet_get') result(r)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: hs, cs, dst
      integer(c_int32_t) :: r
    end function c_cmet_get
    function c_ccol_put(hs, cs, what) bind(C, name='ccol_put') result(r)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: hs, cs
      integer(c_int32_t), value :: what
      integer(c_int32_t) :: r
    end function c_ccol_put
    function c_ccol_sl(hs, cs, buf, up) bind(C, name='ccol_sl') result(r)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: hs, cs, buf
      integer(c_int32_t), value :: up
      integer(c_int32_t) :: r
    end function c_ccol_sl
    function c_ccol_run(hs, cs, cbh, mode, dt, ch4b, toa, season) bind(C, name='ccol_run') result(r)
      import :: c_ptr, c_int32_t, c_float
      type(c_ptr), value :: hs, cs, cbh
      integer(c_int32_t), value :: mode, season
      real(c_float), value :: dt, ch4b, toa
      integer(c_int32_t) :: r
    end function c_ccol_run
    function c_ccol_get_dev(hs, cs, cbh, which, dst) bind(C, name='ccol_get_dev') result(r)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: hs, cs, cbh, dst
      integer(c_int32_t), value :: which
      integer(c_int32_t) :: r
    end function c_ccol_get_dev
    function c_ccol_ocd_setup(hs, cs, nopt, npair, psp, popt, ncoef, ext, emode) &
           & bind(C, name='ccol_ocd_setup') result(r)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: hs, cs, psp, popt, ext, emode
      integer(c_int32_t), value :: nopt, npair, ncoef
      integer(c_int32_t) :: r
    end function c_ccol_ocd_setup
    function c_ccol_ocd(hs, cs, dst) bind(C, name='ccol_ocd') result(r)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: hs, cs, dst
      integer(c_int32_t) :: r
    end function c_ccol_ocd
    function c_ccol_map(hs, buf, up) bind(C, name='ccol_map') result(r)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: hs, buf
      integer(c_int32_t), value :: up
      integer(c_int32_t) :: r
    end function c_ccol_map
  end interface

  type Tchem_rules
    !private
    integer, dimension(max_transformations) :: iTransformTypes, iAerosolDynTypes, &
                                             & iWhomToApplyTransform, iWhomToApplyAerDyn
    integer :: nTransformations=int_missing, nAerosolDynamics=int_missing
    character(len=fnlen) :: filename_photo_lut = char_missing
    logical :: need_photo_lut = .false.
    logical :: need_cb7_photo_lut = .false.      ! For backward compactibility of the old CB5 text-based phototables. 
    logical :: useDynamicAlbedo = .false.        ! By default use static albedo for photolysis
    real :: defaultStaticAlbedo = 0.3            ! Some default value   
    integer :: PhotoO3col = int_missing          ! Use O3 column to calculate photolysis 
                                          !can be standard_atmosphere, massmap or meteo_column 
    logical :: ifPhotoAOD  = .false.             ! Use AOD to calculate photolysis
    integer :: cloud_model_for_photolysis = simple_cloud
    real :: photoAODwavelength = real_missing    ! Wavelength to use for photolysis attenuation by AOD
    logical :: ifOnesAdjust  = .false.             ! Use ONES tracer to adjust concentrations
    type(Tchem_rules_passive) :: rulesPassive    ! Passive self-degrading substance
    type(Tchem_rules_radioactive) :: rulesRadioactive
    type(Tchem_rules_pollen) :: rulesPollen
    type(Tchem_rules_DMAT_S) :: rulesSulphurDMAT
    type(Tchem_rules_acidBasic) :: rulesAcidBasic
!    !type(Tchem_rules_sea_salt) :: rulesSeaSalt
!    !type(Tchem_rules_POP) :: rulesPOP
    type(Tchem_rules_cbm5_SOA) :: rulesCBM5_SOA
    type(Tchem_rules_cbm5_strato_SOA) :: rulesCBM5_strato_SOA
    type(Tchem_rules_cbm7_SOA) :: rulesCBM7_SOA
    type(Tchem_rules_cbm7_strato_SOA) :: rulesCBM7_strato_SOA
    type(Tchem_rules_AerDynBasic) :: rulesAerDynBasic
    type(Tchem_rules_AerDynSimple) :: rulesAerDynSimple
    type(Tchem_rules_AerDynMidAtm) :: rulesAerDynMidAtmosph
    type(Tchem_rules_AerDynVBS) :: rulesAerDynVBS
    type(silam_species), dimension(:), allocatable :: expected_species   ! if aerosol dynamics wants it strict
    type(Taerosol_rules) :: rulesAerosol
    type(Toptical_density_rules), pointer :: rulesOpticDens  => null()
    type(TchemicalRunSetup), pointer :: ChemRunSetup  => null()
    type(Tdeposition_rules), pointer :: rulesDeposition  => null()
    ! The below must be nullified
    real, dimension(:), pointer :: low_cnc_trsh => null(), low_mass_trsh => null(), &
                                 & mass_lagr_particle => null(), &
                                 & low_cnc_trsh_frw => null(), low_mass_trsh_frw => null(), &
                                 & low_cnc_trsh_adj => null(), low_mass_trsh_adj => null()
    integer :: LowMassThresh  = LowMassThreshUseEmission
    logical :: ifLowMassThreshAllocated = .false.
    character(len=clen), dimension(max_aux_cocktails) :: auxCocktName = ''
    integer :: nAuxCocktails=int_missing
    type(silja_logical) :: defined = silja_false

  end type Tchem_rules
  public Tchem_rules



  ! Allowed types of transformations. INFO ONLY HERE. The real declarations are
  ! in the corresponding modules
  ! 
  ! need to make these public for the box model:
  ! 
  public transformation_passive
  !public species_radioactive
  !public species_pollen
  public transformation_sulphur_dmat
  public transformation_acid_basic
  public transformation_radioactive
  public transformation_cbm5_SOA
  public transformation_cbm5_strato_SOA
  public transformation_cbm7_SOA
  public transformation_cbm7_strato_SOA

  public aerosol_dynamics_basic
  public aerosol_dynamics_simple
  public aerosol_dynamics_Mid_Atmosph
  public aerosol_dynamics_VBS
  
  public transform_passive
  public transform_aerdynbasic
  public transform_acid_basic
  public transform_dmat
  public transform_radioactive
  public transform_aerdynsimple
  public transform_cbm5_SOA
  public transform_cbm5_SOA_adj
  public transform_cbm5_strato_SOA
  public transform_cbm5_strato_SOA_adj
  public transform_cbm7_SOA
  public transform_cbm7_SOA_adj
  public transform_cbm7_strato_SOA
  public transform_cbm7_strato_SOA_adj
  public transform_AerDynMidAtm
  public transform_AerDynVBS
  public prepare_step_cbm5_SOA
  public prepare_step_cbm5_strato_SOA
  public prepare_step_cbm7_SOA
  public prepare_step_cbm7_strato_SOA
  !--------------------------------------------------------------------
  !
  ! The global meteo_input data structure and an array of the local meteo_input ones
  !
  type(Tmeteo_input), dimension(:), allocatable, private, target, save :: pMeteo_input_local

  real, dimension(:,:,:), allocatable, save, private :: cb4_h_start_array
  !
  ! Thread-owned scratch stuff
  !
  type Tchemical_thread_stuff
    real, dimension(:,:),  allocatable :: garb_array  ! nSrc, nSpecies
    real, dimension(:,:),  allocatable :: cncTrn ! nSpecies,1:mapTransport%nSrc
    real, dimension(:),  allocatable :: cncAer ! 1:mapAerosol%nSpecies
    real, dimension(:),  allocatable :: cncSL  ! 1:mapShortLived%nSpecies
    real, dimension(:,:),  allocatable :: photorates ! 1:num_react, 1:nz_dispersion
    real, dimension(:),  allocatable :: aodext ! 1:nz_disperson  !!!Only first source here
    real, dimension(:),  allocatable :: aodscat ! 1:nz_disperson
    real, dimension(:),  allocatable :: o3column ! 1:nz_disperson,     !Ozone column above
    real, dimension(:),  allocatable :: numconc ! 1:nz_disperson     !number concentration 
    real, dimension(:),  allocatable :: soot_col ! 1:nz_disperson
    real, dimension(:),  allocatable :: pwc_col ! 1:nz_disperson
    real, dimension(:),  allocatable :: tau_above_bott ! 1:nz_disperson
    real, dimension(:,:),  allocatable :: metdat ! meteo_input%nQuantities  1:nz_disperson
    real, dimension(:,:),  allocatable :: reactRates ! 1:nSrc, 1:nRates
  end type Tchemical_thread_stuff

  type Tchemical_stuff
     type (Tchemical_thread_stuff), dimension(:), allocatable :: arrStuff
     type (Silja_Logical) :: defined = silja_false
  end type Tchemical_stuff

  type (Tchemical_stuff), private,  target,save :: ChemStuff  ! Container for temporary things

#ifdef FORCING_TOP
integer, private, save :: indOzoneToForce = int_missing
#endif




CONTAINS

  !***********************************************************************************


  subroutine global_chemical_init(chemRules, timestep, timestep_output, &  ! input
                                & speciesEmission, nSpeciesEmission, &     ! input
                                & speciesTransport, nSpeciesTransport, &      ! output
                                & speciesShortlived, nSpeciesShortlived, &    ! output
                                & speciesAerosol, nSpeciesAerosol, nReactRates)  ! output
    ! 
    ! This subroutine (eventually) collects the emission species from
    ! the source, the required transport species from transformations,
    ! and sets the chemistry rules for individual modules. It should
    ! be called when the source is chemically initialized.
    ! 
    ! The algorithm is as follows:
    ! 
    ! 1. Get a list of emission species from the source. These for the
    ! emission cocktail. 
    !
    ! 2. The transformations requested in chemical
    ! rules can now add the species they require to the *transport*
    ! cocktail. Transformations (currently radioactive and cb4) that
    ! require specific species indexing are given priority. Actually,
    ! the emission species could be handed to the transformations at
    ! this point (for instance, radioactive will then choose the
    ! nuclide chains). 
    !
    ! 3. Finally, if some emission species are not in
    ! the transport cocktail, they are added.
    !
    implicit none
    
    !type(Tsilam_namelist), intent(in) :: nlChem ! Chemistry namelist
!    type(silam_source), intent(in) :: source

    type(Tchem_rules), intent(inout) :: chemRules
    type(silja_interval), intent(in) :: timestep, timestep_output
    type(silam_species), dimension(:),  pointer :: speciesEmission      ! input
    type(silam_species), dimension(:),  pointer :: speciesTransport, speciesShortlived, &
                                                 & speciesAerosol ! output
    integer, intent(in) :: nspeciesEmission
    integer, intent(out) :: nspeciesTransport, nspeciesShortlived, nSpeciesAerosol, nReactRates
    integer, dimension(:), allocatable :: iClaimedSpecies

    integer :: nspeciesEmisAux
    type(silam_species), dimension(:),  pointer :: speciesEmisAux      

    ! Local declarations
    integer :: iTmp, stat, nspecies_aux
    type(silam_species), dimension(:), pointer :: speciesTmp, speciesTmp2, speciesTmp3, species_aux
    logical :: ifActive
    type(Tcocktail_descr) :: descr_aux_cockt
    logical :: ifSpecies


   
!    integer ::  nspeciesTmpShort, nspeciesTmpTransp, nspeciesTmpAero

    nSpeciesTransport = 0
    nSpeciesShortlived = 0
    nSpeciesAerosol = 0
    nReactRates = 0
    nSpeciesEmisAux = 0
    nullify(speciesTransport, speciesShortlived, speciesAerosol, speciesEmisAux )
    !
    ! This array allows the transformation procedures to claim specific emission species
    ! to their ownership. This means that the corresponding transformation knows this
    ! species, knows what to do with it and how to treat the corresponding transport species.
    ! Note that the aerosol dynamics is a separate line, so the chemical part is (:,1) and 
    ! aerosol dynamics is in (:,2).
    ! The species unclaimed by anyone will be at the end added "as-is". That would mean that 
    ! they are just transported without any trasnformation - but with deposition as written 
    ! in the chemical database.
    !
    if(error)return

#ifdef DEBUG 
        call msg("global_chemical_init got species emission", nSpeciesEmission)
        if (nSpeciesEmission > 0) call report(speciesEmission)
        call msg("END species emission")
#endif


    !!!! 
    !!!! Copy emission list to local temporary 
    call addSpecies(speciesEmisAux, nspeciesEmisAux , speciesEmission, nspeciesEmission)      

    ! 
    ! Include auxiliary species to local temporary
    do iTmp=1,chemRules%nAuxCocktails
      call msg("Adding AUX cocktail: "//trim(chemRules%auxCocktName(iTmp)))
      call set_cocktail_description(chemRules%auxCocktName(iTmp), descr_aux_cockt, ifSpecies)
      if (error) return
      call get_inventory(descr_aux_cockt, species_aux, nspecies_aux)
      if (error) return
      if (fu_fails(nspecies_aux > 0, 'Aux Cocktail given but no species found', 'global_chemical_init')) return 
      call addSpecies(speciesEmisAux, nspeciesEmisAux,  species_aux, nspecies_aux)
      if (error) return
      deallocate(species_aux)
    enddo

    !! Now feed speciesEmisAux instead of speciesEmission to all the claiming magic

    allocate(iClaimedSpecies(nspeciesEmisAux))
    iClaimedSpecies(1:nspeciesEmisAux) = -1


    !
    ! 1. if a specific ordering is needed, it is handled first.
    !
    do iTmp = 1, chemRules%nTransformations
      select case(chemRules%iTransformTypes(iTmp))
!!$      case (radioactive_flag)
!!$        call inventory(chemRules%rulesRadioactive, speciesTmpTransp, speciesTmpShort,&
!!$                     & nspeciesTmpShort, nspeciesTmp)
!!$        call addSpecies(speciesTmp, speciesTmp)
!!$        call addSpecies(speciesTmp2, speciesTmpShortlived)
!!$        exit

      case(transformation_cbm5_SOA)
        call init_chemicals_cbm5_SOA()
        call inventory_cbm5_SOA(chemRules%rulesCBM5_SOA, &
                     & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                     & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                     & iClaimedSpecies)
!        call addSpecies(speciesTransport, nSpeciesTransport, speciesTmp, nspeciesTmpTransp)
        call registerSpeciescbm5_SOA(chemRules%rulesCBM5_SOA, &
                           & speciesTransport, speciesShortlived, speciesAerosol, &
                           & nspeciesTransport, nspeciesShortlived, nspeciesAerosol)
      case(transformation_cbm5_strato_SOA)
        call init_chemicals_cbm5_strato_SOA()
        call inventory_cbm5_strato_SOA(chemRules%rulesCBM5_strato_SOA, &
                     & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                     & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                     & iClaimedSpecies)
!        call addSpecies(speciesTransport, nSpeciesTransport, speciesTmp, nspeciesTmpTransp)
        call registerSpeciescbm5_strato_SOA(chemRules%rulesCBM5_strato_SOA, &
                           & speciesTransport, speciesShortlived, speciesAerosol, &
                           & nspeciesTransport, nspeciesShortlived, nspeciesAerosol)
      case(transformation_cbm7_SOA)
        call init_chemicals_cbm7_SOA()
        call inventory_cbm7_SOA(chemRules%rulesCBM7_SOA, &
                     & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                     & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                     & iClaimedSpecies)
!        call addSpecies(speciesTransport, nSpeciesTransport, speciesTmp, nspeciesTmpTransp)
        call registerSpeciescbm7_SOA(chemRules%rulesCBM7_SOA, &
                           & speciesTransport, speciesShortlived, speciesAerosol, &
                           & nspeciesTransport, nspeciesShortlived, nspeciesAerosol)
      case(transformation_cbm7_strato_SOA)
        call init_chemicals_cbm7_strato_SOA()
        call inventory_cbm7_strato_SOA(chemRules%rulesCBM7_strato_SOA, &
                     & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                     & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                     & iClaimedSpecies)
!        call addSpecies(speciesTransport, nSpeciesTransport, speciesTmp, nspeciesTmpTransp)
        call registerSpeciescbm7_strato_SOA(chemRules%rulesCBM7_strato_SOA, &
                           & speciesTransport, speciesShortlived, speciesAerosol, &
                           & nspeciesTransport, nspeciesShortlived, nspeciesAerosol)
      case(int_missing)
        exit
      case default
        continue
      end select
  
    end do


    !
    ! 2. Then all the rest.
    !
    do iTmp = 1, chemRules%nTransformations

      ifActive = .true.
      select case(chemRules%iTransformTypes(iTmp))

      case(transformation_passive)
        call inventoryPassive(chemRules%rulesPassive, &
                     & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                     & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                     & iClaimedSpecies)
!        call addSpecies(speciesTransport, nspeciesTransport, speciesTmp, nspeciesTmpTransp)
        call registerSpeciesPassive(chemRules%rulesPassive, &
                           & speciesTransport, speciesShortlived, speciesAerosol, &
                           & nspeciesTransport, nspeciesShortlived, nspeciesAerosol)
      
      case(transformation_pollen)
        call inventoryPollen(chemRules%rulesPollen, &
                     & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                     & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                     & iClaimedSpecies)
        call registerSpeciesPollen(chemRules%rulesPollen, &
                           & speciesTransport, speciesShortlived, speciesAerosol, &
                           & nspeciesTransport, nspeciesShortlived, nspeciesAerosol)

      case(transformation_sulphur_dmat)
        call init_chemicals_dmat()
        call inventory_dmat(chemRules%rulesSulphurDMAT, &
                     & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                     & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                     & iClaimedSpecies, ifActive)
        call register_species_dmat(chemRules%rulesSulphurDMAT, &
                            & speciesTransport, speciesShortlived, speciesAerosol, &
                            & nspeciesTransport, nspeciesShortlived, nspeciesAerosol)

      case(transformation_acid_basic)
        call init_chemicals_acid_basic()
        call inventory_acid_basic(chemRules%rulesAcidBasic, &
                     & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                     & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                     & iClaimedSpecies)
        call registerSpeciesAcidBasic(chemRules%rulesAcidBasic, &
                           & speciesTransport, speciesShortlived, speciesAerosol, &
                           & nspeciesTransport, nspeciesShortlived, nspeciesAerosol)

      case(transformation_cbm5_SOA, transformation_cbm5_strato_SOA, transformation_cbm7_SOA, transformation_cbm7_strato_SOA)
        ! Handled above.
        continue

      case(transformation_radioactive)
        call init_radioactive(chemRules%rulesRadioactive, &
                     & speciesEmisAux, speciesTransport,&
                     & nspeciesEmisAux, nSpeciesTransport, &
                     & iClaimedSpecies, ifActive, timestep, timestep_output)
      case(int_missing)
        exit

      case default
        call msg('All transformations in the run:',chemRules%iTransformTypes(1:chemRules%nTransformations))
        call msg('Transformation type: ', chemRules%iTransformTypes(iTmp))
        call set_error('Strange transformation', 'global_chemical_init')
        return
      end select
      if (error) return
      !
      ! If the chemical module decides that it has nothing to do, it can switch itself out
      !
      if(.not. ifActive) chemRules%iTransformTypes(iTmp) = int_missing
#ifdef DEBUG
if (nSpeciesTransport > 0) then
  call msg('Transport species after chemistry: ',nSpeciesTransport, chemRules%iTransformTypes(iTmp))
  call report(speciesTransport)
  call msg('End transport species')
else
  call msg('No transport species so far (after chemistry)')
endif
#endif
    end do  ! iTransformations

    ! 
    ! 3b. Include auxiliary species requested by user via 'auxiliary_cocktail'
    ! Has to be done before aerosol dynamics: it checkes for some species
    !
    do iTmp=1,chemRules%nAuxCocktails
      call msg("Adding AUX cocktail: "//trim(chemRules%auxCocktName(iTmp)))
      call set_cocktail_description(chemRules%auxCocktName(iTmp), descr_aux_cockt, ifSpecies)
      if (error) return
      call get_inventory(descr_aux_cockt, species_aux, nspecies_aux)
      if (error) return
      if (fu_fails(nspecies_aux > 0, 'Aux Cocktail given but no species found', 'global_chemical_init')) return 
      call addSpecies(speciesTransport, nSpeciesTransport, species_aux, nspecies_aux)
      if (error) return
      deallocate(species_aux)
    enddo

    !
    ! Finally, the aerosol dynamics
    !
    do iTmp = 1, chemRules%nAerosolDynamics

      select case(chemRules%iAerosolDynTypes(iTmp))
        case(aerosol_dynamics_basic)
          call full_species_lst_4_ADB(chemRules%rulesAerDynBasic, &
                       & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                       & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                       & iClaimedSpecies)
!          call addSpecies(speciesTransport, nSpeciesTransport,  speciesTmp, nspeciesTmpTransp)
!          call addSpecies(speciesAerosol, nSpeciesAerosol, speciesTmp3, nspeciesTmpAero)
!          call registerSpecies(chemRules%rulesAerDynBasic, &
!                             & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
!                             & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
!                             & iClaimedSpecies)

        case(aerosol_dynamics_simple)
          call full_spec_lst_4_AerDynSimple(chemRules%rulesAerDynSimple, &
                       & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                       & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                       & iClaimedSpecies)
!          call addSpecies(speciesTransport, nSpeciesTransport,  speciesTmp, nspeciesTmpTransp)
          call registerSpecies_4_AerDynSimple(chemRules%rulesAerDynSimple, &
                             & speciesTransport, speciesShortlived, &
                             & nSpeciesTransport, nSpeciesShortlived)

        case(aerosol_dynamics_Mid_Atmosph)
          call full_spec_lst_4_AerDynMidAtm(chemRules%rulesAerDynMidAtmosph, &
                        & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                        & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                        & iClaimedSpecies)
          call registerSpecies(chemRules%rulesAerDynMidAtmosph, &
                             & speciesTransport, speciesShortlived, speciesAerosol, &
                             & nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol) !, &
!                             & passenger_tickets)
        
        case (aerosol_dynamics_VBS)
          call full_spec_lst_4_AerDynVBS(chemRules%rulesAerDynVBS, &
                        & speciesEmisAux, speciesTransport, speciesShortlived, speciesAerosol, &
                        & nspeciesEmisAux, nSpeciesTransport, nSpeciesShortlived, nSpeciesAerosol, &
                        & iClaimedSpecies)
          call registerSpecies_4_AerDynVBS(chemRules%rulesAerDynVBS, &
                             & speciesTransport, speciesShortlived, &
                             & nSpeciesTransport, nSpeciesShortlived)
        
        
      case(int_missing)
        exit

      case default
        call msg('All aerosol dynamics in the run:', chemRules%iAerosolDynTypes(1: chemRules%nAerosolDynamics))
        call msg('Strange aerosol dynamic type: ', chemRules%iAerosolDynTypes(iTmp))
        call set_error('Strange aerosol dynamics', 'global_chemical_init')
        return
      end select
      if (error) return
#ifdef DEBUG
call msg('Transport species after aerosol dynamics: ',nSpeciesTransport, chemRules%iAerosolDynTypes(iTmp))
do stat = 1, nSpeciesTransport
  call report(speciesTransport(stat))
end do
#endif
    end do   ! aerosol dynamics

    !
    ! 3. Include remainingspecies not required by any transformation.
    call addSpecies(speciesTransport, nSpeciesTransport, speciesEmisAux, nspeciesEmisAux)

!!#ifdef DEBUG
!!call msg('Transport species after inclusion emission species: ',nSpeciesTransport, chemRules%iAerosolDynTypes(iTmp))
!!do stat = 1, nSpeciesTransport
!!  call report(speciesTransport(stat))
!!end do
!!#endif

    !!! Cleanup the temporary
    deallocate(speciesEmisAux)
    nullify(speciesEmisAux)
    nspeciesEmisAux = 0


    ! 4. We now know the final number of transport and shortlived
    ! species and we can allocate the lists.

    if (nSpeciesTransport == 0) then
      call set_error('No transport species', 'global_chemical_init')
      return
    else
      call msg('')
      call msg('Global chemical init. Transport species: ',nSpeciesTransport)
      do iTmp = 1, nSpeciesTransport
        call report(speciesTransport(iTmp))
      end do
    end if

    !
    ! In case the aerosol species are present, we have to raise the flag in chemical rules
    !
    chemRules%rulesAerosol%ifNumberCnc = (nSpeciesAerosol > 0)
    
!!$    if (nSpeciesShortlived > 0) then
!!$      allocate(speciesShortlived(nSpeciesShortlived), stat=stat)
!!$      if (stat /= 0) then
!!$        call set_error('Allocate failed', 'global_chemical_init')
!!$        return
!!$      end if
!!$      speciesShortlived(1:nSpeciesShortlived) = speciesTmpShortlived(1:nSpeciesShortlived)
!!$    end if

    ! Knowing emission and transport species, we can set the according
    ! adaptor in chemRunSetup
    ! 
    call msg('Mapping emission species to transport ones')

    call create_mode_projection(speciesEmission, nSpeciesEmission, &    ! emission
                              & speciesTransport,nSpeciesTransport, &   ! transport
                              & speciesAerosol, nSpeciesAerosol, &      ! aerosol
                              & chemRules%ChemRunSetup%refEmis2Transp_mass, &   ! mapping for mass emission
                              & chemRules%ChemRunSetup%refEmis2Transp_nbr, &    ! mapping for number emission
                              & .true.)        ! if full-spectrum check
    if(error)return
    call msg('Done emission to transport mapping')

    if (chemRules%ifPhotoAOD) &
      call init_photoatt_lut(speciesTransport, nSpeciesTransport, chemRules%photoAODwavelength)
      call msg('Memusage after init_photoatt_lut  kB', fu_system_mem_usage() )
    if(error)return

    !
    ! Upon creating the transformation structures, we can initialise the deposition ones
    !
    call init_deposition(speciesTransport, nSpeciesTransport, chemRules%rulesDeposition)
    if(error)return

    deallocate(iClaimedSpecies)

  end subroutine global_chemical_init


  !***************************************************************************

  subroutine add_transformation_input_needs(chemRules, &
                                          & q_met_dyn, q_met_stat, q_disp_dyn, q_disp_stat, &
                                          & meteo_input_global)
    !
    ! Collects the input data requests from all chemical modules and
    ! returns the meteorological part in q_static and q_dynamic arrays.
    ! This switch is for historical reasons and in general the Tmeteo_input
    ! structures are more universal. 
    !
    implicit none

    ! Imported parameters
    type(Tchem_rules), intent(in) :: chemRules
    integer, dimension(:), intent(inout) :: q_met_dyn, q_met_stat, q_disp_dyn, q_disp_stat
    type(Tmeteo_input), intent(out) :: meteo_input_global
    
    ! Local variables
    integer :: iTmp, iType, nMeteoInputs, iMetInput
    logical :: ifNeedPhotolysis

    if(.not.(chemRules%defined == silja_true))then
      call set_error('Undefined chemistry rules','transformation_input_needs')
      return
    endif

    iMetInput = 0

    ! The last one for wet deposition
    nMeteoInputs = chemRules%nTransformations + chemRules%nAerosolDynamics + 1
    if (chemRules%need_photo_lut) then
        nMeteoInputs = nMeteoInputs + 1
      if (chemRules%ifPhotoAOD) nMeteoInputs = nMeteoInputs + 1
    endif

    allocate(pMeteo_input_local(nMeteoInputs), stat=iTmp)

    if(iTmp /= 0)then
      call set_error('Failed memory allocation for meteo_input_local','transformation_input_needs')
      return
    endif

    do iType = 1, chemRules%nTransformations

      select case(chemRules%iTransformTypes(iType))

        case(transformation_passive)
          call passive_proc_input_needs(chemRules%rulesPassive, pMeteo_input_local(iType))
                
        case(transformation_pollen)
          call pollen_proc_input_needs(chemRules%rulesPollen, pMeteo_input_local(iType))

        case(transformation_sulphur_dmat)
          call sulphur_dmat_input_needs(chemrules%rulesSulphurDMAT, pMeteo_input_local(iType))

        case(transformation_acid_basic)
          call acidBasic_input_needs(chemRules%rulesAcidBasic, pMeteo_input_local(iType))

        case(transformation_cbm5_SOA)
          call cbm5_SOA_input_needs(chemRules%rulesCBM5_SOA, pMeteo_input_local(iType))
          
        case(transformation_cbm5_strato_SOA)
          call cbm5_strato_SOA_input_needs(chemRules%rulesCBM5_strato_SOA, pMeteo_input_local(iType))
          
        case(transformation_cbm7_SOA)
          call cbm7_SOA_input_needs(chemRules%rulesCBM7_SOA, pMeteo_input_local(iType))

        case(transformation_cbm7_strato_SOA)
          call cbm7_strato_SOA_input_needs(chemRules%rulesCBM7_strato_SOA, pMeteo_input_local(iType))
          
        case(transformation_radioactive)
          call radioactive_input_needs(chemRules%rulesRadioactive, pMeteo_input_local(iType))

!!$        case(species_persistent_organics)
!!$          call POP_cocktail_input_needs(chemRules%rulesPOP, chemRules%rulesAerosol, &
!!$                                      & q_dynamicTmp, q_staticTmp)
        case(int_missing)
          ! if transformation was claimed inactive by init_XXX (e.g. init_radioactive) 
          ! chemRules%iTransformTypes(iType) is set to int_missing
          cycle

        case default
          call msg('Unknown transformationi: no, type:',iType, chemRules%iTransformTypes(iType))
          call set_error('Unknown transformation type','transformation_input_needs')
          return
      end select

    end do  ! active transformations

    !
    ! The same for aerosol dynamics
    !
    iMetInput = chemRules%nTransformations  !! Assign it in case nAerosolDynamics = 0
    do iType = 1, chemRules%nAerosolDynamics
      iMetInput = iMetInput + 1
      select case(chemrules%iAerosolDynTypes(iType))

        case(aerosol_dynamics_basic)
          call AerDynBasic_input_needs(chemRules%rulesAerDynBasic, pMeteo_input_local(iMetInput))

        case(aerosol_dynamics_simple)
          call AerDynSimple_input_needs( pMeteo_input_local(iMetInput))

        case(aerosol_dynamics_Mid_Atmosph)
          call AerDynMidAtm_input_needs(pMeteo_input_local(iMetInput))
          
                          
        case(aerosol_dynamics_VBS)
            call AerDynVBS_input_needs(pMeteo_input_local(iMetInput))
            
        case default
          call msg('Unknown aerosol dynamics type:',iType)
          call set_error('Unknown aerosol dynamics type','transformation_input_needs')
          return
      end select

    end do  ! Active aerosol dynamics
   
    !
    ! Check if photolysis is needed
    !
    if (chemRules%need_photo_lut) then
      iMetInput = iMetInput +1
      call photolysis_input_needs(chemRules%useDynamicAlbedo, chemRules%photoO3col == meteo_column, &
            &chemRules%cloud_model_for_photolysis,  pMeteo_input_local(iMetInput))

      if (chemRules%ifPhotoAOD) then
        iMetInput = iMetInput +1
        call  optical_column_input_needs(chemRules%rulesOpticDens, pMeteo_input_local(iMetInput))
      endif
    endif

    iMetInput = iMetInput +1
    call wet_deposition_input_needs(chemRules%rulesDeposition, pMeteo_input_local(iMetInput))

    !
    ! Having all the local requests collected, we can define the global meteo_input structure
    !
    call define_meteo_input(meteo_input_global, pMeteo_input_local, nMeteoInputs)
    if(error)return

    !
    ! Now we have to turn the nice structure to the arrays, as requested from the dispersion_models
    !
    do iType = 1, meteo_input_global%nQuantities

      if(meteo_input_global%q_type(iType) == meteo_dynamic_flag)then
        iTmp = fu_merge_integer_to_array(meteo_input_global%quantity(iType), q_met_dyn)

      elseif(meteo_input_global%q_type(iType) == meteo_single_time_flag)then
        iTmp = fu_merge_integer_to_array(meteo_input_global%quantity(iType), q_met_stat)

      elseif(meteo_input_global%q_type(iType) == dispersion_dynamic_flag)then
        iTmp = fu_merge_integer_to_array(meteo_input_global%quantity(iType), q_disp_dyn)

      elseif(meteo_input_global%q_type(iType) == dispersion_single_time_flag)then
        iTmp = fu_merge_integer_to_array(meteo_input_global%quantity(iType), q_disp_stat)

      else
        call msg('Unknown type of input data:',meteo_input_global%q_type(iType))
        call set_error('Unknown type of input data','add_transformation_input_needs')
        return
      endif

    end do  ! cycle over requested quantities

  end subroutine add_transformation_input_needs


  !************************************************************************************
  
  subroutine get_tla_chemistry(chemrules, traj)
    !
    ! Collect transformations' requests for tangent linearization. If tangent linear
    ! is not allowed, corresponding subroutine sets error. 
    !
    implicit none
    type(Tchem_rules), intent(in) :: chemrules
    type(t_tla_trajectory), intent(inout) :: traj

    integer :: iType, iTrans, n
    !
    ! Scan transformation types - some of them need TLA and other stuff stored
    !
    do iType = 1, chemrules%nTransformations
      iTrans = chemrules%iTransformTypes(iType)
      select case(iTrans)
        case(transformation_passive)
          n = fu_tla_size_passive(chemrules%rulesPassive)
          if (n>0)  call add_tla_traj(iTrans, traj, n)
        case(transformation_sulphur_dmat)
          n = fu_tla_size_dmat(chemrules%rulesSulphurDMAT)
          if (n>0)  call add_tla_traj(iTrans, traj, n)
        case(transformation_acid_basic)
!          n = fu_tla_size_acid_basic(chemrules%rulesAcidBasic)
!          if (n>0)  call add_tla_traj(iTrans, traj, n)
        case(transformation_cbm5_SOA)
          n = fu_tla_size_cbm5_SOA(chemrules%rulesCBM5_SOA)
          if (n>0)  call add_tla_traj(iTrans, traj, n)
        case(transformation_cbm5_strato_SOA)
!          n = fu_tla_size_cbm5_strato_SOA(chemrules%rulesCBM5_strato_SOA)
!          if (n>0)  call add_tla_traj(iTrans, traj, n)
        case(transformation_cbm7_SOA)
          n = fu_tla_size_cbm7_SOA(chemrules%rulesCBM7_SOA)
          if (n>0)  call add_tla_traj(iTrans, traj, n)
        case(transformation_cbm7_strato_SOA)
!          n = fu_tla_size_cbm7_strato_SOA(chemrules%rulesCBM7_strato_SOA)
!          if (n>0)  call add_tla_traj(iTrans, traj, n)
        case(transformation_radioactive)
!          n = fu_tla_size_radioactive(chemrules%rulesRadioactive)
!          if (n>0)  call add_tla_traj(iTrans, traj, n)
        case(int_missing)
          exit ! no more transformations
        case default
          call set_error('Unsupported transformation', 'get_tladj_chemistry')
      end select      ! transform type
      if (error) return
    end do  ! transformation types
    !
    ! The same for aerosol dynamics
    !
    do iType = 1, chemRules%nAerosolDynamics
      select case(chemrules%iAerosolDynTypes(iType))
        case(aerosol_dynamics_basic)
!          required = fu_if_tla_required(chemRules%rulesAerDynBasic)
        case(aerosol_dynamics_simple)
          n = fu_tla_size_ADS(chemRules%rulesAerDynSimple)
          if (n>0)  call add_tla_traj(aerosol_dynamics_simple, traj, n) 
        case(aerosol_dynamics_Mid_Atmosph)
!          required = fu_if_tla_required(chemRules%rulesAerDynMAAD)
        case(aerosol_dynamics_VBS)
          n = fu_tla_size_VBS(chemRules%rulesAerDynVBS)
          if (n>0)  call add_tla_traj(aerosol_dynamics_VBS, traj, n) 
        case default
          call msg('Unknown aerosol dynamics type:',iType)
          call set_error('Unknown aerosol dynamics type','get_tla_chemistry')
          return
      end select
      if (error) return
    end do  ! Active aerosol dynamics
    !
    ! Same for deposition: need TLA to store?
    ! Note that TLA may be needed for scavenging but not for dry deposition
    !
    n = fu_tla_size_scav(chemrules%rulesDeposition)
    if (error) return
    ! FIXME no TLA for scav: both forward
    !!! if (n>0) call add_tla_traj(scavAny, traj, n)

    if (chemRules%need_photo_lut .or. chemRules%rulesDeposition%scavengingType == scav2020) then
       !aodext, aodscat soot_col numconc o3column
      call add_tla_traj(photoAny, traj, 5)
    endif

  end subroutine get_tla_chemistry


  !************************************************************************************

  subroutine transform_maps(mapTransport, mapShortLived, mapAerosol, mapDryDep, mapWetDep, &
                          & mapReactRates, &
                          & pBoundaryBuffer, &
                          & garbage, tla_traj, &
                          & met_buf, disp_buf, meteo_input, &
                          & aer_att_surf, cld_att_surf, aer_att_0, cld_att_0, &
                          & pHorizInterpStruct, pVertInterpStruct, &
                          & ifHorizInterp, ifVertInterp, &
                          & ifDryDep_cumulative_in_output, ifWetDep_cumulative_in_output, &
                          & chemRules, seconds, now)
    !
    ! Main chemistry and aerosol transformation routine fo Eulerian environment
    !
    implicit none
    type(Tmass_map), intent(inout) :: mapTransport, mapShortlived, mapAerosol, mapDryDep, mapWetDep, mapReactRates
    type(TboundaryBuffer), pointer :: pBoundaryBuffer
    real, dimension(:,:), intent(inout) :: garbage
    type(t_tla_trajectory), target, intent(in) :: tla_traj
    type(Tfield_buffer), pointer :: met_buf, disp_buf
    type(Tmeteo_input), intent(in) :: meteo_input
    type(THorizInterpStruct), intent(in) :: pHorizInterpStruct
    type(TVertInterpStruct), intent(in) :: pVertInterpStruct
    logical, intent(in) :: ifHorizInterp, ifVertInterp
    type(silja_logical), intent(in) :: ifDryDep_cumulative_in_output, ifWetDep_cumulative_in_output
    type(Tchem_rules), intent(inout) :: chemRules
    type(silja_time), intent(in) :: now
    real, intent(in) :: seconds
    real, dimension(:,:), intent(out) :: aer_att_surf, cld_att_surf, aer_att_0, cld_att_0

    integer :: ix, iy, i3d, iSrc, iTransf, iSpecies, status, ind_dz, i1d, cbm_type, itransf_cbm, &
             & nReact, nSpTr
    real, dimension(:,:), pointer :: cncTrn
    real, dimension(:,:), pointer :: garb_array, photorates, reactRates, metdat_col
    real, dimension(:), pointer :: soot_col, pwc_col, tau_above_bott, o3column
    real :: cell_volume, cell_area, zenith_cos, lat, lon, dz
    real, dimension(:), pointer :: cell_size_x, cell_size_y, dz_past, dz_future, cncAer, cncSL, &
         & aodext,  aodscat, metdat, cell_mass_past, cell_mass_future, numconc
    logical :: have_cb4,  print_it
    real, dimension(:), pointer :: tla_point
    real, dimension(:,:), pointer :: tla_column
    integer :: ithread, iLev, iSoot, istat
    integer :: iPass, nPass, icell_gpu    ! GPU chemistry: pass 1 pack, GPU solve, pass 2 unpack
    logical :: gpu_cb5
    character(len=20) :: chGpuCnt
    real, dimension(:,:,:), allocatable, save :: gpu_pwc
    real, dimension(:,:,:), allocatable, save :: gpu_met   ! meteo columns of pass 1, reused in pass 2
    real :: fixed_albedo, ssa !, tcc_photo, tcc_scav
    logical, save :: if_first = .true.
    character(len=*), parameter :: sub_name = 'transform_maps'
    integer, save :: indO3, n_soot
    real :: mass_air, mass_ones !!Masses of ir and of ones for the cell
    integer, dimension(:), allocatable, save :: ind_soot
    integer, save :: ind_air_mass, iSpOnes
    real, dimension(:), allocatable, save :: frac_soot, diam, density

    character(len=180) :: chTmp


     nSpTr = mapTransport%nSpecies
    if (if_first) then
      call allocate_scav_amount(mapTransport)  !! allocate_scav_amount -- module varable in depositions
      if (chemRules%cloud_model_for_photolysis == detailed_cloud) then
        allocate(frac_soot(nSpTr), diam(nSpTr),  density(nSpTr), ind_soot(nSpTr))
        call data_for_photolysis_and_cld_model(mapTransport, chemRules, indO3, ind_soot, &
             & frac_soot, n_soot, density, diam)
      endif
      if (chemRules%ifOnesAdjust) then
        call msg("Chemistry will use ones tracer as cell size")
        iSpOnes = select_single_species(mapTransport%species, mapTransport%nSpecies, &
                          & 'ones', in_gas_phase, real_missing)
        if (error .or. (iSpOnes < 1)) then
          call set_error("Couldn't find 'ones' species", sub_name)
          return
        endif
      endif
      if_first = .false.
    end if

    !call msg_warning('Skipping chemistry')
    !return

    if (chemRules%nTransformations + chemRules%nAerosolDynamics == 0 .and. &
         & chemRules%rulesDeposition%scavengingType == scavNoScav) return

    if (.not. ChemStuff%defined == silja_true) then
      if (defined(mapReactRates)) then
        nReact = mapReactRates%nSpecies
      else
        nReact = 100   !Whatever size
                             ! Have no clue wher to get num_reactions
                                               ! for photorates, took 100
      endif
       call init_chemisryStuff(mapTransport%nSrc, mapTransport%nSpecies, &
                             & mapAerosol%nSpecies, mapShortLived%nSpecies, &
                             & nReact,  meteo_input%nQuantities, & 
                             & mapTransport%n3d)
       if (error) return
    endif


    ind_dz = fu_index(disp_buf, cell_size_z_flag)
    if (ind_dz < 1) then
      call set_error('Failed to find the dz field', sub_name)
      return
    end if
    
    ind_air_mass = fu_index(disp_buf, disp_cell_airmass_flag)
    if (ind_air_mass < 1 .and. chemRules%ifOnesAdjust) then
      call set_error('Failed to find the disp_cell_airmass field', sub_name)
      return
    end if
    
    cell_size_x => fu_grid_data(dispersion_cell_x_size_fld)
    cell_size_y => fu_grid_data(dispersion_cell_y_size_fld)

    if (fu_index(transformation_cbm5_SOA, chemrules%iTransformTypes) > 0) then
      cbm_type = transformation_cbm5_SOA
    else if (fu_index(transformation_cbm5_strato_SOA, chemrules%iTransformTypes) > 0) then
      cbm_type = transformation_cbm5_strato_SOA
    else if (fu_index(transformation_cbm7_SOA, chemrules%iTransformTypes) > 0) then
      cbm_type = transformation_cbm7_SOA
    else if (fu_index(transformation_cbm7_strato_SOA, chemrules%iTransformTypes) > 0) then
      cbm_type = transformation_cbm7_strato_SOA
    else
      cbm_type = int_missing
    end if
    itransf_cbm = fu_index(cbm_type, chemrules%iTransformTypes)
    have_cb4 = cbm_type /= int_missing .and. chemrules%iWhomToApplyTransform(itransf_cbm) == eulerian_flag

    if (have_cb4 .and. .not. allocated(cb4_h_start_array)) then
      ! Speedup for (or other KPP schemes): use the initial step length stored at previous
      ! step for each grid cell.
      allocate(cb4_h_start_array(mapTransport%n3d, mapTransport%nx, mapTransport%ny), &
             & stat=status)
      if(fu_fails(status == 0, 'Allocate failed', sub_name))return
      cb4_h_start_array(:,:,:) = abs(seconds)
    end if

    if (seconds < 0 .and. have_cb4 .and. .not. defined(tla_traj)) then
      call set_error('Have cb4, timestep < 0 but no linearization trajectory', sub_name)
      return
    end if


    if (chemRules%useDynamicAlbedo) then 
       fixed_albedo = real_missing  !!Use it from meteo input
    else
       fixed_albedo = chemRules%defaultStaticAlbedo
    end if
    
    !-------------------------------------------------------------------------
    !
    ! The main cycle over the grid
    !

    !call msg('Total N before transformation:', get_total_n(mapTransport))
    if (cbm_type == transformation_cbm5_SOA .and. seconds > 0) call cb5_dump_control()

    gpu_cb5 = .false.
    if (cbm_type == transformation_cbm5_SOA .and. seconds > 0) then
      if (fu_cb5_gpu_wanted()) then
        if (defined(tla_traj) .or. mapTransport%nSrc /= 1 .or. defined(mapReactRates)) then
          call msg_warning('GPU chemistry needs forward run, 1 source, no reaction-rate output: CPU used', &
                         & sub_name)
        else
          gpu_cb5 = .true.
          call cb5_gpu_setup(chemRules%rulesCBM5_SOA, mapTransport%n3d * mapTransport%nx * mapTransport%ny)
          if (error) return
          gpu_cb5 = fu_cb5_gpu_wanted()   ! .false. if the GPU solver could not be created
          if (gpu_cb5 .and. .not. allocated(gpu_pwc)) allocate(gpu_pwc(mapTransport%n3d, mapTransport%nx, mapTransport%ny))
          if (gpu_cb5 .and. .not. allocated(gpu_met)) allocate(gpu_met(size(ChemStuff%arrStuff(0)%metdat,1) * &
                       & mapTransport%n3d, mapTransport%nx, mapTransport%ny))
        endif
      endif
    endif
    if (gpu_cb5 .and. ccol_state == 0) then   ! GPU column chemistry: decide once
      if (allocated(ind_soot)) then
        call ccol_setup(mapTransport, mapShortLived, chemRules, meteo_input, itransf_cbm, fixed_albedo, &
                      & size(ChemStuff%arrStuff(0)%photorates, 1), n_soot, ind_soot, frac_soot, density, diam)
        if (error) return
      else
        ccol_state = -1
      endif
    endif
    if (gpu_cb5 .and. ccol_state > 0) then    ! run: everything on the GPU; check: GPU pass 1 first
      chGpuCnt = 'chem_gpu_col'
      call start_count(chCounterNm = chGpuCnt)
      call ccol_begin(mapTransport, mapShortLived, mapWetDep, garbage, met_buf, disp_buf, meteo_input, &
                    & aer_att_surf, cld_att_surf, aer_att_0, cld_att_0, pHorizInterpStruct, pVertInterpStruct, &
                    & ifHorizInterp, ifVertInterp, ind_dz, chemRules, seconds, now)
      call stop_count(chCounterNm = chGpuCnt)
      if (error .or. ccol_state == 1) return
    endif

    nPass = 1
    if (gpu_cb5) nPass = 2

    do iPass = 1, nPass
    chGpuCnt = 'chem_gpu_pass' // trim(fu_str(iPass))
    if (gpu_cb5) call start_count(chCounterNm = chGpuCnt)

    !$OMP PARALLEL if (if_OMP_chemistry) DEFAULT(SHARED) PRIVATE(metdat, metdat_col, reactRates, ix, iy, i3d, itransf, isrc, print_it, &
    !$OMP & cell_volume, cell_area, zenith_cos, lat, lon, dz_past, dz_future, dz, i1d, garb_array, cncTrn, & !tcc_photo, tcc_scav, mass_air, mass_ones, &
    !$OMP & photorates, aodext, aodscat, o3column, cncAer, cncSL, ithread, soot_col, pwc_col, tau_above_bott, ssa, iSoot, &
    !$OMP &  tla_point, tla_column, numconc, icell_gpu)

    iThread = 0
    !$ iThread = OMP_GET_THREAD_NUM()
     
    metdat_col       => ChemStuff%arrStuff(iThread)%metdat(:,:) !!nMetInput, nz
    garb_array   => ChemStuff%arrStuff(iThread)%garb_array(:,:)
    cncTrn       => ChemStuff%arrStuff(iThread)%cncTrn(:,:)
    cncAer       => ChemStuff%arrStuff(iThread)%cncAer(:)
    cncSL        => ChemStuff%arrStuff(iThread)%cncSL(:)
    photorates   => ChemStuff%arrStuff(iThread)%photorates(:,:)
    aodext       => ChemStuff%arrStuff(iThread)%aodext(:)
    aodscat      => ChemStuff%arrStuff(iThread)%aodscat(:)
    o3column     => ChemStuff%arrStuff(iThread)%o3column(:)
    numconc      => ChemStuff%arrStuff(iThread)%numconc(:)
    soot_col     => ChemStuff%arrStuff(iThread)%soot_col(:)
    pwc_col      => ChemStuff%arrStuff(iThread)%pwc_col(:)
    tau_above_bott      => ChemStuff%arrStuff(iThread)%tau_above_bott(:)
    reactRates   => ChemStuff%arrStuff(iThread)%reactRates(:,:)

    aodext(:) = 0.  !! If no phoyolysis AOD, these guys should be zeroed
    aodscat(:) = 0.
    
    garb_array(1:mapTransport%nSrc, 1:mapTransport%nSpecies) = 0.0
    o3column(:) = real_missing !! (1:nLev,1:nSrc) should not be used uninitialized
    
    if (cbm_type == transformation_cbm5_SOA) call prepare_step_cbm5_SOA()
    if (cbm_type == transformation_cbm5_strato_SOA) call prepare_step_cbm5_strato_SOA()
    if (cbm_type == transformation_cbm7_SOA) call prepare_step_cbm7_SOA()
    if (cbm_type == transformation_cbm7_strato_SOA) call prepare_step_cbm7_strato_SOA()

    !$OMP DO collapse (2) schedule (guided)
    do iy = 1, mapTransport%ny
      do ix = 1, mapTransport%nx
        if (error) cycle

        i1d = (iy-1)*mapTransport%nx + ix

        if (gpu_cb5 .and. iPass == 2) then   ! the same meteo as in pass 1
          metdat_col(:, 1:mapTransport%n3d) = reshape(gpu_met(:, ix, iy), (/size(metdat_col,1), mapTransport%n3d/))
        else
          call fill_in_meteo_input_column(meteo_input, metdat_col, &
                                 & met_buf, disp_buf, &
                                 & ix, iy, mapTransport%n3d, &
                                 & pHorizInterpStruct, pVertInterpStruct, &  ! meteo to disp
                                 & ifHorizInterp, ifVertInterp)
          if (gpu_cb5) gpu_met(:, ix, iy) = reshape(metdat_col(:, 1:mapTransport%n3d), (/size(gpu_met,1)/))
        endif

        lat = fu_lat_geographical_from_grid(real(ix), real(iy), dispersion_grid)
        lon = fu_lon_geographical_from_grid(real(ix), real(iy), dispersion_grid)
        zenith_cos = fu_solar_zenith_angle_cos(lon, lat, now)
        if (error) cycle

        if ((chemRules%need_photo_lut .or. chemRules%rulesDeposition%scavengingType == scav2020) &
            & .and. iPass == 1) then
           tla_column => null()
           if (defined(tla_traj)) then
             tla_column => fu_get_tla_column(tla_traj, photoAny, ix, iy)
           end if

          if (chemRules%ifPhotoAOD) then
            if (seconds > 0) then
               call get_photoatt_aod(metdat_col, & 
                    & mapTransport%arM(1:mapTransport%nSpecies,1:mapTransport%nSrc,1:mapTransport%n3d,ix,iy),&
                    & aodext, aodscat)
               if (error) cycle
               if (associated(tla_column)) then !! Store TL  aodext, aodscat
                  tla_column(1,:) = aodext(:)
                  tla_column(2,:) = aodscat(:)
               endif
            else !!restore TL
                  aodext(:)  = tla_column(1,:)
                  aodscat(:) = tla_column(2,:)
            endif
          !else  !!These guys should be zeroed above 
          !  aodext(:) = F_NAN
          !  aodscat(:) = F_NAN 
          endif

          if (chemRules%cloud_model_for_photolysis == detailed_cloud) then
            if (seconds > 0) then
              soot_col = 0.0
              do iSoot = 1, n_soot
                soot_col = soot_col + frac_soot(iSoot)*mapTransport%arM(ind_soot(iSoot), 1, 1:mapTransport%n3d, ix,iy) &
                     & / (cell_size_x(i1d)*cell_size_y(i1d))
              end do
              if (associated(tla_column)) tla_column(3,:) = soot_col(:) !! Store TL  soot_col
            else
              soot_col(:) = tla_column(3,:)
            endif
          end if


          if (chemRules%cloud_model_for_photolysis == detailed_cloud .or. chemRules%rulesDeposition%scavengingType == scav2020) then
            if (seconds > 0) then
              call aerosol_number_conc(mapTransport%arM(1:mapTransport%nSpecies, 1:mapTransport%nSrc, 1:mapTransport%n3d, ix,iy), &
                                                       & metdat_col, density, diam, numconc)
              if (associated(tla_column)) tla_column(4,:) = numconc(:) !! Store TL  numconc
            else
              numconc(:) = tla_column(4,:)
            endif
            call compute_water_cloud_properties(numconc, metdat_col, soot_col, pwc_col, tau_above_bott, ssa)
          end if

          if (chemRules%need_photo_lut) then 
            !calculate the ozone column above (in Dobson units)
            if (chemRules%PhotoO3col == mass_map) then
              if (seconds > 0) then
                call get_o3column(metdat_col, mapTransport%arM(indO3,1:mapTransport%nSrc,1:mapTransport%n3d,ix,iy), o3column)
                if (associated(tla_column)) tla_column(5,:) = o3column(:) !! Store TL  o3column
              else
                o3column(:) = tla_column(5,:)
              endif

              !call msg('RISTO TEST O3: ix,iy,Ozone column: ', (/real(ix), real(iy), o3column(1,1) /) )
            endif
            if (error) cycle

            !NOTE: Only the first source is used for o3column when calculating the photorates!!!!
            call get_photorates_column(metdat_col, zenith_cos, fixed_albedo, now, aodext, &
                 & aodscat, o3column, photorates, chemRules%ifPhotoAOD, &
                 & chemRules%PhotoO3col, tau_above_bott, ssa, chemRules%cloud_model_for_photolysis, &
                 & aer_att_surf(ix,iy), cld_att_surf(ix,iy), cld_att_0(ix,iy), aer_att_0(ix,iy))
          end if
          if (error) cycle
        end if
        if (gpu_cb5) then   ! the cloud water profile is needed again for the scavenging in pass 2
          if (iPass == 1) then
            gpu_pwc(:, ix, iy) = pwc_col(1:mapTransport%n3d)
          else
            pwc_col(1:mapTransport%n3d) = gpu_pwc(:, ix, iy)
          endif
        endif

        if (seconds < 0) then
           tla_column => null()
           !if (defined(tla_traj)) then
           !  tla_column => fu_get_tla_column(tla_traj, scavAny, ix, iy)
           !end if
           !! Same for forwatd and adjoint FIXME pretend we are forward
           call scavenge_column(mapTransport, mapWetDep, garb_array, tla_column, seconds, &
                & chemRules%rulesDeposition, chemRules%low_mass_trsh, metdat_col, ix, iy, pwc_col)
           if(error)call set_error('Trouble with scavenging', sub_name)
        end if

        do i3d = 1, mapTransport%n3d
          
          if (error) cycle

          print_it = .false. !ix == 30 .and. iy == 55 .and. now >= fu_set_time_utc(2009,12,19,20,0,0.)


          metdat => metdat_col(:,i3d)
          dz_past => disp_buf%p4d(ind_dz)%past%p2d(i3d)%ptr
          dz_future => disp_buf%p4d(ind_dz)%future%p2d(i3d)%ptr
          dz = met_buf%weight_past*dz_past(i1d) + (1.0-met_buf%weight_past)*dz_future(i1d)
          cell_volume = dz * cell_size_x(i1d) * cell_size_y(i1d)
          cell_area = cell_size_x(i1d) * cell_size_y(i1d)

          if (chemRules%ifOnesAdjust) then
            mass_air = disp_buf%p4d(ind_air_mass)%past%p2d(i3d)%ptr(i1d) * met_buf%weight_past + &
                     & disp_buf%p4d(ind_air_mass)%future%p2d(i3d)%ptr(i1d) * (1.0-met_buf%weight_past)

            mass_ones = mapTransport%arM(iSpOnes,1,i3d,ix,iy)
            if (.not. ( mass_ones > 0 )) then
              call set_error("Strane mass_ones="//fu_str(mass_ones)//" at (i3d,ix,iy)=("//&
                 &fu_str(i3d)//","//fu_str(ix)//","//fu_str(iy)//")", sub_name)
              cycle
            endif
            cell_volume = cell_volume * mass_ones / mass_air !! more ones -- biger cell
          endif

          !
          ! Masses are to be turned into concentrations
          !
          cncTrn(1:mapTransport%nSpecies,1:mapTransport%nSrc) = &
                         & mapTransport%arM(1:mapTransport%nSpecies,1:mapTransport%nSrc,i3d,ix,iy) / &
                         & cell_volume
          if (iPass == 2) then  ! short-lived species of pass 1 (e.g. DMAT) for the aerosol dynamics
            if (mapShortLived%nSpecies > 0) cncSL(1:mapShortLived%nSpecies) = &
                 & mapShortLived%arM(1:mapShortLived%nSpecies,1,i3d,ix,iy) / cell_volume
          else
            cncSL(1:mapShortLived%nSpecies) = 0.0
          endif
!          mapTransport%arM(1:mapTransport%nSpecies,1:mapTransport%nSrc,i3d,ix,iy) = &
!                         & mapTransport%arM(1:mapTransport%nSpecies,1:mapTransport%nSrc,i3d,ix,iy) / &
!                         & cell_volume
          garb_array(1:mapTransport%nSrc, 1:mapTransport%nSpecies) = &
                                & garb_array(1:mapTransport%nSrc, 1:mapTransport%nSpecies) / cell_volume

          do iSrc = 1, mapTransport%nSrc

if (print_it) then
  !   if (print_it) call ooops("here")
call msg('Dump, x,y,z,Src=('+fu_str(ix)+','+fu_str(iy)+','+fu_str(i3d), isrc)
do iSpecies = 1, meteo_input%nQuantities
  call msg(fu_quantity_string(meteo_input%quantity(iSpecies)))
enddo
call msg('metdat:',metdat(1:meteo_input%nQuantities))
do iSpecies = 1, mapTransport%nSpecies
  call msg('Mass before all calls:' + &
         & fu_str(mapTransport%species(iSpecies)), &
         & cncTrn(iSpecies,isrc))
end do
endif
            
            ! Aerosol dynamics, adjoint ===============================================================
            
            if (seconds < 0) then
              do iTransf = 1, chemRules%nAerosolDynamics
                ! skip lagrangian-only transform:
                if(.not. fu_if_eulerian_present(chemrules%iWhomToApplyAerDyn(iTransf)))cycle 
                
#ifdef DEBUG_MORE
                call check_mass_vector(cnctrn(1:maptransport%nspecies,isrc), &
                                     & garb_array(isrc,:), &
                                     & maptransport%species, 'chem manager, before adj ad:'+fu_str(itransf), &
                                     & chemrules%low_cnc_trsh, &
                                     & maptransport%nspecies, ix, iy, i3d, print_it)
                if (error) continue
#endif
                
                select case(chemrules%iAerosolDynTypes(iTransf))
                case(aerosol_dynamics_basic)
                  call set_error('aerosol_dynamics_basic is not available for adjoint', sub_name)
                  
                  
!                  cncAer(1:mapAerosol%nSpecies) = &   ! used only here
!                               & mapAerosol%arM(1:mapAerosol%nSpecies,isrc,i3d,ix,iy) / cell_volume
!!                  cncSL(1:mapShortLived%nSpecies) = 0.
!                  call transform_AerDynBasic(chemRules%rulesAerDynBasic, &
!                                           & cncTrn(1:mapTransport%nSpecies,isrc), &
!                                           & cncSL(1:mapShortLived%nSpecies), &
!                                           & cncAer(1:mapAerosol%nSpecies), &
!                                           & chemRules%low_cnc_trsh, &
!                                           & garb_array(isrc,:), &
!                                           & chemRules%ChemRunSetup%mapVolume2NumberCnc, &
!                                           & metdat, &
!                                           & seconds, &
!                                           & print_it)
!                  mapAerosol%arM(1:mapAerosol%nSpecies,isrc,i3d,ix,iy) = &
!                                                          & cncAer(1:mapAerosol%nSpecies) * cell_volume
!
                case(aerosol_dynamics_simple)
                  tla_point => fu_get_tla_point(tla_traj, aerosol_dynamics_simple, i3d, ix, iy)
                  !! Adjoint
                  call transform_AerDynSimple(cncTrn(1:mapTransport%nSpecies,isrc), &
                                            & cncSL(1:mapShortLived%nSpecies), &
                                            & tla_point, &
                                            & chemRules%rulesAerDynSimple, &
                                            & metdat, seconds, zenith_cos)

                case(aerosol_dynamics_Mid_Atmosph)
                  call set_error('aerosol_dynamics_Mid_Atmosph is not available for adjoint', sub_name)
                  
                  !call transform_AerDynMidAtm(cncTrn(1:mapTransport%nSpecies,isrc), &
                  !                          & cncSL(1:mapShortLived%nSpecies), &
                  !                          & cncAer(1:mapAerosol%nSpecies), &
                  !                          & garb_array(isrc,:), &
                  !                          & chemRules%rulesAerDynMidAtmosph, &
                  !                          & chemRules%low_cnc_trsh, &
                  !                          & metdat, &
                  !                          & seconds, &
                  !                          & mapTransport%nSpecies, &
                  !                          & mapTransport%Species, ix, iy, i3d, &
                  !                          & print_it)                         

                case(aerosol_dynamics_VBS)
                  ! Adjoint does not work without TLA
                  tla_point => fu_get_tla_point(tla_traj, aerosol_dynamics_VBS, i3d, ix, iy)
                  call transform_AerDynVBS(cncTrn(1:mapTransport%nSpecies,isrc), chemRules%rulesAerDynVBS, &
                                             & metdat, seconds, tla_point)
                  
                case(int_missing)
                  continue

                case default
                  call msg('Unknown aerosol dynamics:',chemrules%iAerosolDynTypes(itransf))
                  call set_error('Unknown aerosol dynamics', sub_name)
                  cycle
                end select
              enddo    ! nAerosolDynamics
            else
              ! forward run
              if (debug_level > 0) then
                call check_mass_vector(cncTrn(1:mapTransport%nSpecies,isrc), &
                                     & garb_array(iSrc,:), &
                                     & mapTransport%species, 'chem manager, before chemistry', &
                                     & chemRules%low_cnc_trsh, &
                                     & mapTransport%nSpecies, ix, iy, i3d, print_it)
              end if
            end if   ! if seconds < 0

            !
            ! Chemical transformations, forward and adjoint =================================================
            !
            do iTransf = 1, chemRules%nTransformations
              ! skip lagrangian-only transfomr:
              if(.not. fu_if_eulerian_present(chemrules%iWhomToApplyTransform(iTransf)))cycle 
              if (gpu_cb5) then   ! pass 1: up to and incl. CB5 (packing), pass 2: from CB5 (unpacking)
                if (iPass == 1 .and. iTransf > itransf_cbm) exit
                if (iPass == 2 .and. iTransf < itransf_cbm) cycle
              endif
#ifdef DUMP_MORE
call msg('before the chemistry call:' + fu_str(chemrules%iTransformTypes(itransf)))
do iSpecies = 1, mapTransport%nSpecies
  call msg('Mass before the next call:' + &
         & fu_str(mapTransport%species(iSpecies)), &
         & cncTrn(iSpecies,isrc))
end do
#endif
              select case(chemrules%iTransformTypes(itransf))
                case(transformation_passive)
                  call transform_passive(cncTrn(1:mapTransport%nSpecies,isrc), &
                                       & chemRules%rulesPassive, &
                                       & metdat, i3d, &
                                       & seconds, print_it)
                                     
                case(transformation_pollen)
                  call transform_pollen(cncTrn(1:mapTransport%nSpecies,isrc), &
                                       & chemRules%rulesPollen, &
                                       & metdat, &
                                       & seconds, &
                                       & print_it)

                case (transformation_sulphur_dmat)
                  tla_point => null()
                  if (defined(tla_traj)) then
                    tla_point => fu_get_tla_point(tla_traj, transformation_sulphur_dmat, i3d, ix, iy)
                  end if
                  call transform_dmat(cncTrn(1:mapTransport%nSpecies,isrc), &  ! handles also adjoint
                                    & cncSL(1:mapShortLived%nSpecies), &
                                    & chemRules%rulesSulphurDMAT, &
                                    & metdat_col, i3d, mapTransport%n3d, &
                                    & zenith_cos, &
                                    & now, &
                                    & lat, &
                                    & lon, &
                                    & seconds, tla_point, cell_volume, cell_area, &
                                    & mapTransport%species, mapTransport%nSpecies)

                  !transform_dmat(vSp, vSp_SL, rules, metdat_col, i3d, n3d, zenith_cos, now, lat, lon, timestep_sec, vtla, cell_volume, cell_area, species, nSpecies)
                  
                case (transformation_acid_basic)
                  call transform_acid_Basic(cncTrn(1:mapTransport%nSpecies,isrc), &  ! no adjoint
                                          & cncSL(1:mapShortLived%nSpecies), &
                                          & chemRules%rulesAcidBasic, &
                                          & metdat, &
                                          & seconds, &
                                          & garb_array(isrc,:), &
                                          & zenith_cos, &
                                          & mapTransport%species, &
                                          & chemRules%low_cnc_trsh, &
                                          & .false., & ! if report (ix == 100 .and. iy == 100 .and. i3d == 1))
                                          & ix, iy, i3d, &
                                          & lat, lon, now, &
                                          & print_it)


                case (transformation_cbm5_SOA)
                  tla_point => null()
                  if (defined(tla_traj)) then
                    tla_point => fu_get_tla_point(tla_traj, cbm_type, i3d, ix, iy)
                  end if
                  if (gpu_cb5) then
                    icell_gpu = i3d + mapTransport%n3d * ((ix-1) + mapTransport%nx * (iy-1))
                    if (iPass == 1) then
                      call transform_cbm5_SOA(cncTrn(1:mapTransport%nSpecies,isrc), &
                                              & tla_point, &
                                              & photorates(:, i3d), &
                                              & chemRules%rulesCBM5_SOA, &
                                              & metdat, &
                                              & seconds, &
                                              & garb_array(isrc,:), &
                                              & zenith_cos, lat, &
                                              & cb4_h_start_array(i3d,ix,iy), &
                                              & now, &
                                              & print_it, gpu_icell=icell_gpu, gpu_vol=cell_volume)
                    else
                      call cb5_gpu_unpack_cell(cncTrn(1:mapTransport%nSpecies,isrc), garb_array(isrc,:), &
                                             & cb4_h_start_array(i3d,ix,iy), icell_gpu, print_it)
                    endif
                  else if (seconds > 0) then

                    call transform_cbm5_SOA(cncTrn(1:mapTransport%nSpecies,isrc), &
                                              & tla_point, &
                                              & photorates(:, i3d), &
                                              & chemRules%rulesCBM5_SOA, &
                                              & metdat, &
                                              & seconds, &
                                              & garb_array(isrc,:), &
                                              & zenith_cos, lat, &
                                              & cb4_h_start_array(i3d,ix,iy), &
                                              & now, &
                                              & print_it)
                  else
                    call transform_cbm5_SOA_adj(cncTrn(1:mapTransport%nSpecies,isrc), &
                                                  & tla_point, &
                                                  & photorates(:, i3d), &
                                                  & chemRules%rulesCBM5_SOA, &
                                                  & metdat, &
                                                  & seconds, &
                                                  & garb_array(isrc,:), &
                                                  & zenith_cos, lat, &
                                                  & now, &
                                                  & print_it)

                  end if

                  
                case (transformation_cbm5_strato_SOA)
                  tla_point => null()
                  if (defined(tla_traj)) then
                    tla_point => fu_get_tla_point(tla_traj, cbm_type, i3d, ix, iy)
                  end if

                  if (seconds > 0) then
                    call transform_cbm5_strato_SOA(cncTrn(1:mapTransport%nSpecies,isrc), &
                                              & tla_point, &
                                              & photorates(:, i3d), &
                                              & chemRules%rulesCBM5_strato_SOA, &
                                              & metdat, &
                                              & seconds, &
                                              & garb_array(isrc,:), &
                                              & zenith_cos, lat, &
                                              & cb4_h_start_array(i3d,ix,iy), &
                                              & now, &
                                              & print_it)
                  else
                    call transform_cbm5_strato_SOA_adj(cncTrn(1:mapTransport%nSpecies,isrc), &
                                                  & tla_point, &
                                                  & photorates(:, i3d), &
                                                  & chemRules%rulesCBM5_strato_SOA, &
                                                  & metdat, &
                                                  & seconds, &
                                                  & garb_array(isrc,:), &
                                                  & zenith_cos, lat, &
                                                  & now, &
                                                  & print_it)

                  end if

                  
                case (transformation_cbm7_SOA)
                  tla_point => null()
                  if (defined(tla_traj)) then
                    tla_point => fu_get_tla_point(tla_traj, cbm_type, i3d, ix, iy)
                  end if

                  if (seconds > 0) then
                    call transform_cbm7_SOA(cncTrn(1:mapTransport%nSpecies,isrc), &
                                              & tla_point, &
                                              & photorates(:, i3d), &
                                              & chemRules%rulesCBM7_SOA, &
                                              & metdat, &
                                              & seconds, &
                                              & garb_array(isrc,:), &
                                              & zenith_cos, lat, &
                                              & cb4_h_start_array(i3d,ix,iy), &
                                              & now, &
                                              & print_it)
                  else
                    call transform_cbm7_SOA_adj(cncTrn(1:mapTransport%nSpecies,isrc), &
                                                  & tla_point, &
                                                  & photorates(:, i3d), &
                                                  & chemRules%rulesCBM7_SOA, &
                                                  & metdat, &
                                                  & seconds, &
                                                  & garb_array(isrc,:), &
                                                  & zenith_cos, lat, &
                                                  & now, &
                                                  & print_it)

                  end if

                  
                case (transformation_cbm7_strato_SOA)
                  tla_point => null()
                  if (defined(tla_traj)) then
                    tla_point => fu_get_tla_point(tla_traj, cbm_type, i3d, ix, iy)
                  end if

                  if (seconds > 0) then
                    call transform_cbm7_strato_SOA(cncTrn(1:mapTransport%nSpecies,isrc), &
                                              & tla_point, &
                                              & photorates(:, i3d), &
                                              & chemRules%rulesCBM7_strato_SOA, &
                                              & metdat, &
                                              & seconds, &
                                              & garb_array(isrc,:), &
                                              & zenith_cos, lat, &
                                              & cb4_h_start_array(i3d,ix,iy), &
                                              & now, &
                                              & print_it)
                  else
                    call transform_cbm7_strato_SOA_adj(cncTrn(1:mapTransport%nSpecies,isrc), &
                                                  & tla_point, &
                                                  & photorates(:, i3d), &
                                                  & chemRules%rulesCBM7_strato_SOA, &
                                                  & metdat, &
                                                  & seconds, &
                                                  & garb_array(isrc,:), &
                                                  & zenith_cos, lat, &
                                                  & now, &
                                                  & print_it)

                  end if

                  
                case (transformation_radioactive)
                  call transform_radioactive(cncTrn(1:mapTransport%nSpecies,isrc), &   ! no adjoint
!                                            & mapTransport%arM(:,isrc,i3d,ix,iy), &
                                           & chemRules%rulesRadioactive, &
                                           & metdat,&
                                           & seconds, &
                                           & print_it)
                  if(i3d == 1)then
                    !
                    ! Radioactive decay is defined also for the deposited species but
                    ! the actual decay must be computed only if cumulative output is requested
                    ! For rates, we need just that - rates, i.e. no decay is allowed.
                    ! Since species-wise definition is technically allowed, have to be careful here
                    !
                    if(fu_true(ifDryDep_cumulative_in_output))then
                    call transform_radioactive(mapDryDep%arM(:,isrc,1,ix,iy), &
                                             & chemRules%rulesRadioactive, &
                                             & metdat,&
                                             & seconds, &
                                             & print_it)
                    elseif(fu_false(ifDryDep_cumulative_in_output))then
                    else
                      call set_error('Dry deposition averaging type silja_undefined is not allowed in radioactive runs', &
                                   & sub_name)
                      cycle
                    endif
                    if(fu_true(ifWetDep_cumulative_in_output))then
                    call transform_radioactive(mapWetDep%arM(:,isrc,1,ix,iy), &
                                             & chemRules%rulesRadioactive, &
                                             & metdat,&
                                             & seconds, &
                                             & print_it)
                    elseif(fu_false(ifWetDep_cumulative_in_output))then
                    else
                      call set_error('Wet deposition averaging type silja_undefined is not allowed in radioactive runs', &
                                   & sub_name)
                      cycle
                    endif
                  endif  ! i3d ==1
                case(int_missing)
                  continue
                case default
                  call msg('Unknown transformation:',chemrules%iTransformTypes(itransf))
                  call set_error('Unknown transformation', sub_name)
                  cycle
              end select
              if (error) cycle
            end do      ! iTransf
            
            ! Aerosol dynamics, forward ===============================================================
            
            if (seconds > 0 .and. chemRules%nAerosolDynamics > 0 .and. (.not. gpu_cb5 .or. iPass == 2)) then
             

#ifdef DEBUG_MORE
call check_mass_vector(cncTrn(1:mapTransport%nSpecies,isrc), &
                     & garb_array(iSrc,:), &
                     & mapTransport%species, 'chem manager, before AD', chemRules%low_cnc_trsh, &
                     & mapTransport%nSpecies, ix, iy, i3d, print_it)
#endif

              do iTransf = 1, chemRules%nAerosolDynamics
                ! skip lagrangian-only transform
                if(.not. fu_if_eulerian_present(chemrules%iWhomToApplyAerDyn(iTransf)))cycle 
#ifdef DUMP
call msg('before the aerosol dynamics call:' + fu_str(chemrules%iAerosolDynTypes(itransf)))
do iSpecies = 1, mapTransport%nSpecies
  call msg('Mass before the next call:' + &
         & fu_str(mapTransport%species(iSpecies)), &
         & cncTrn(iSpecies,isrc))
end do
#endif
                select case(chemrules%iAerosolDynTypes(iTransf))
                case(aerosol_dynamics_basic)
                  cncAer(1:mapAerosol%nSpecies) = &
                       & mapAerosol%arM(1:mapAerosol%nSpecies,isrc,i3d,ix,iy) / cell_volume
                  call transform_AerDynBasic(chemRules%rulesAerDynBasic, &
                                           & cncTrn(1:mapTransport%nSpecies,isrc), &
                                           & cncSL(1:mapShortLived%nSpecies), &
                                           & cncAer(1:mapAerosol%nSpecies), &
!                                           & mapTransport%arM(:,isrc,i3d,ix,iy), &
!                                           & mapShortlived%arM(:,isrc,i3d,ix,iy), &
!                                           & mapAerosol%arM(:,isrc,i3d,ix,iy), &
                                           & chemRules%low_cnc_trsh, &
                                           & garb_array(isrc,:), &
                                           & chemRules%ChemRunSetup%mapVolume2NumberCnc, &
                                           & metdat, &
                                           & seconds, print_it)
                  mapAerosol%arM(1:mapAerosol%nSpecies,isrc,i3d,ix,iy) = &
                                                    & cncAer(1:mapAerosol%nSpecies) * cell_volume
!                       & mapAerosol%arM(1:mapAerosol%nSpecies,isrc,i3d,ix,iy) * cell_volume

                case(aerosol_dynamics_simple)
                  tla_point => null()
                  if (defined(tla_traj)) then 
                    tla_point => fu_get_tla_point(tla_traj, aerosol_dynamics_simple, i3d, ix, iy)
                  end if
                  call transform_AerDynSimple(cncTrn(1:mapTransport%nSpecies,isrc), &
                                            & cncSL(1:mapShortLived%nSpecies), &
                                            & tla_point, &
                                            & chemRules%rulesAerDynSimple, &
                                            & metdat, seconds, zenith_cos)

                case(aerosol_dynamics_Mid_Atmosph)
                  call transform_AerDynMidAtm(cncTrn(1:mapTransport%nSpecies,isrc), &
                                            & cncSL(1:mapShortLived%nSpecies), &
                                            & cncAer(1:mapAerosol%nSpecies), &
                                            & garb_array(isrc,:), &
                                            & chemRules%rulesAerDynMidAtmosph, &
                                            & chemRules%low_cnc_trsh, &
                                            & metdat, &
                                            & seconds, &
                                            & mapTransport%nSpecies, &
                                            & mapTransport%Species, ix, iy, i3d, &
                                            & print_it)
                                
                case(aerosol_dynamics_VBS) !!FORWARD
                  tla_point => null()
                  if (defined(tla_traj)) then 
                    tla_point => fu_get_tla_point(tla_traj, aerosol_dynamics_VBS, i3d, ix, iy)
                  end if
!!$OMP CRITICAL(aerdyn)  !This is only to order the error etc messages. Can be removed if one this slows the code too much!
                  call transform_AerDynVBS(cncTrn(1:mapTransport%nSpecies,isrc), chemRules%rulesAerDynVBS, &
                                             & metdat, seconds, tla_point)
!!$OMP END CRITICAL(aerdyn)
                case(int_missing)
                  continue

                case default
                  call msg('Unknown aerosol dynamics:',chemrules%iAerosolDynTypes(itransf))
                  call set_error('Unknown aerosol dynamics', sub_name)
                  cycle
                end select
              enddo    ! nAerosolDynamics
              call check_mass_vector(cncTrn(1:mapTransport%nSpecies,isrc), &
                     & garb_array(iSrc,:), &
                     & mapTransport%species, 'chem manager, after AD', chemRules%low_cnc_trsh, &
                     & mapTransport%nSpecies, ix, iy, i3d, print_it)
            end if   ! seconds > 0 , forward aerosol dynamics

            ! Any trouble?
            !
            if(error .or. print_it)then
               !$OMP  CRITICAL (barkMassVector)
 
              if(error)call set_error('Trouble with chemistry start report', sub_name)
              call msg('ix,iy,i3d,iSrc:' + fu_str(ix) + ',' + fu_str(iy),i3d,iSrc)
              call msg('longitude =',fu_lon_geographical_from_grid(real(ix),real(iy),dispersion_grid))
              call msg('latitude =', fu_lat_geographical_from_grid(real(ix),real(iy),dispersion_grid))
              call msg('start_time =',(/fu_year(now), fu_mon(now), fu_day(now), fu_hour(now), &
                                      & fu_min(now), nint(fu_sec(now))/))
              call msg('end_time =',(/fu_year(now+fu_set_interval_sec(seconds)), &
                                    & fu_mon(now+fu_set_interval_sec(seconds)), &
                                    & fu_day(now+fu_set_interval_sec(seconds)), &
                                    & fu_hour(now+fu_set_interval_sec(seconds)), &
                                    & fu_min(now+fu_set_interval_sec(seconds)), &
                                    & nint(fu_sec(now+fu_set_interval_sec(seconds)))/))
              do iSpecies = 1, meteo_input%nQuantities
                write(unit=chTmp,fmt=*)fu_quantity_short_string(meteo_input%quantity(iSpecies)), &
                                     & ' = ', metdat(iSpecies)
                call msg(chTmp)
              enddo
              call msg("photorates(:, i3d)", photorates(:, i3d))
              call msg('Dump, x,y,z,Src=('+fu_str(ix)+','+fu_str(iy)+','+fu_str(i3d), isrc)
              call msg('Mass before & after:')
              do iSpecies = 1, mapTransport%nSpecies
                write(unit=chTmp,fmt=*)trim(fu_str(mapTransport%species(iSpecies))), ' = ' , &
                                     & mapTransport%arM(iSpecies,iSrc,i3d,ix,iy) / cell_volume, &
                                     & ' mole   ! ', &
                                     & cncTrn(iSpecies,isrc)
                call msg(chTmp)
              end do
              do iSpecies = 1, mapShortLived%nSpecies
                write(unit=chTmp,fmt=*)trim(fu_str(mapShortLived%species(iSpecies))), ' = ' , &
                                     & mapShortLived%arM(iSpecies,iSrc,i3d,ix,iy) / cell_volume, &
                                     & ' mole   ! ', &
                                     & cncSL(iSpecies)
                call msg(chTmp)
              end do
              do iSpecies = 1, mapAerosol%nSpecies
                write(unit=chTmp,fmt=*)trim(fu_str(mapAerosol%species(iSpecies))), ' = ' , &
                                     & mapAerosol%arM(iSpecies,iSrc,i3d,ix,iy) / cell_volume, &
                                     & ' mole   ! ', &
                                     & cncAer(iSpecies)
                call msg(chTmp)
              end do
              call msg("")
              call msg("")
              call msg("Trouble with chemistry end_report")
              print_it = .false.
              !$OMP END CRITICAL (barkMassVector)
              if(error)call set_error('Trouble with chemistry end_report', sub_name)
            endif

#ifdef DUMP
call msg('After all calls')
do iSpecies = 1, mapTransport%nSpecies
  call msg('Mass after all calls:' + &
         & fu_str(mapTransport%species(iSpecies)), &
         & cncTrn(iSpecies,isrc))
end do
#endif
          end do     ! iSrc
          
          if (defined(mapReactRates)) then
             mapReactRates%arM(:,1:mapReactRates%nSrc,i3d,ix,iy) = reactRates(:,1:mapReactRates%nSrc)
          endif

          mapTransport%arM(1:mapTransport%nSpecies,1:mapTransport%nSrc,i3d,ix,iy) = &
               & cncTrn(1:mapTransport%nSpecies,1:mapTransport%nSrc) * &
!               & mapTransport%arM(1:mapTransport%nSpecies,1:mapTransport%nSrc,i3d,ix,iy) * &
               & cell_volume
         if (mapShortLived%nSpecies > 0) then
          mapShortLived%arM(1:mapShortLived%nSpecies,1,i3d,ix,iy) = cncSL(1:mapShortLived%nSpecies) * &
                                                                  & cell_volume
         endif                                                          
          garb_array(1:mapTransport%nSrc, 1:mapTransport%nSpecies) = &
                                & garb_array(1:mapTransport%nSrc, 1:mapTransport%nSpecies) * cell_volume
        end do     !n3d
        
        if (seconds > 0 .and. (.not. gpu_cb5 .or. iPass == 2)) then
           tla_column => null()
           if (defined(tla_traj)) then
             tla_column => fu_get_tla_column(tla_traj, scavAny, ix, iy)
           end if

           call scavenge_column(mapTransport, mapWetDep, garb_array, tla_column, seconds, &
                & chemRules%rulesDeposition, chemRules%low_mass_trsh, metdat_col, ix, iy, pwc_col)
           if(error)call set_error('Trouble with scavenging', sub_name)
        end if
      end do    ! nx
    end do   ! ny
    !$OMP END DO

    !$OMP CRITICAL(transf_maps_work)
    ! Collect the garbage
    garbage(1:mapTransport%nSrc, 1:mapTransport%nSpecies) &
         & = garbage(:,:) + garb_array(1:mapTransport%nSrc,1:mapTransport%nSpecies)
    !$OMP END CRITICAL(transf_maps_work)

    !$OMP END PARALLEL

    if (gpu_cb5) call stop_count(chCounterNm = chGpuCnt)
    if (gpu_cb5 .and. iPass == 1) then   ! all cells packed: integrate them on the GPU
      if (error) return
      if (ccol_state == 2) call ccol_check1(mapTransport, mapShortLived, aer_att_surf, cld_att_surf, &
                                          & aer_att_0, cld_att_0)
      chGpuCnt = 'chem_gpu_solve'
      call start_count(chCounterNm = chGpuCnt)
      call cb5_gpu_run(mapTransport%n3d * mapTransport%nx * mapTransport%ny, seconds, garbage(1,:))
      call stop_count(chCounterNm = chGpuCnt)
      if (error) return
      if (ccol_state == 2) call ccol_check_run2(mapTransport, mapShortLived, mapWetDep, garbage, seconds)
    endif
    end do  ! iPass
    if (gpu_cb5 .and. ccol_state == 2) call ccol_check2(mapTransport, mapShortLived, mapWetDep, garbage)
!call msg("Transform_maps done")


 
  end subroutine transform_maps
  

  !**************************************************************************************

  subroutine transform_lagrangian_part(lpSet, mapDryDep, mapWetDep, &
                                     & garbage, &
                                     & met_buf, disp_buf, meteo_input, &
                                     & pHorizInterpStruct, pVertInterpStruct, &
                                     & ifHorizInterp, ifVertInterp,&
                                     & chemRules, seconds, now)
    !
    ! Main chemistry and aerosol transformation routine for Lagrnagian environment
    !
    implicit none
    
    ! Imported parameters
    type(Tlagrange_particles_set), intent(inout) :: lpSet
    type(Tmass_map), intent(inout) :: mapDryDep, mapWetDep
    real, dimension(:,:), intent(inout) :: garbage
    type(Tfield_buffer), pointer :: met_buf, disp_buf
    type(Tmeteo_input), pointer :: meteo_input
    type(THorizInterpStruct), pointer :: pHorizInterpStruct
    type(TVertInterpStruct), pointer :: pVertInterpStruct
    logical, intent(in) :: ifHorizInterp, ifVertInterp
    type(Tchem_rules), intent(inout) :: chemRules
    type(silja_time), intent(in) :: now
    real, intent(in) :: seconds

    ! Local variables
    integer :: iTransf, iP, iSrc, iSpecies
    real :: cell_volume, lon, lat, zenith_cos, fTmp
    real, dimension(:), pointer :: metdat, cncTrn, cncAer, cncSL
    real, dimension(:,:), pointer :: garb_array
    logical :: print_it
    character(len=100) :: chTmp

    if (chemRules%nTransformations + chemRules%nAerosolDynamics == 0) return

    !
    ! The main cycle over the particles
    !
    ! Garbage comes as an array. For parallelisation, we temporarily use 
    ! a real array which will be private for everyone.
    !

    !$OMP PARALLEL if (if_OMP_chemistry) DEFAULT(SHARED) PRIVATE(metdat, iP, itransf, isrc, iSpecies, &
    !$OMP & cell_volume, zenith_cos, lat, lon, garb_array, print_it, cncTrn, cncAer, cncSL)
    metdat => fu_work_array(meteo_input%nQuantities)
    garb_array => fu_work_array_2D(lpSet%nSrcs,lpSet%nSpeciesTrn)
    cncTrn => fu_work_array(lpSet%nSpeciesTrn)
    cncAer => fu_work_array(lpSet%nSpeciesAer)
    cncSL => fu_work_array(lpSet%nSpeciesSL)
    garb_array(1:lpSet%nSrcs, 1:lpSet%nSpeciesTrn) = 0.0

    !$OMP DO
    do iP = 1, lpSet%nop
      if (error) cycle
      if(lpSet%lpStatus(iP) == int_missing)cycle ! skip void particles
      iSrc = mod(lpSet%lpStatus(iP), 100)
      
      call fill_in_meteo_input(meteo_input, metdat, &
                             & met_buf, disp_buf, &
                             & nint(lpSet%lpDyn(lp_x,iP)), nint(lpSet%lpDyn(lp_y,iP)), &
                             & nint(lpSet%lpDyn(lp_z,iP)), &
                             & pHorizInterpStruct, pVertInterpStruct, &  ! meteo to disp
!                            & ifHorizInterp, ifVertInterp)
                             & .false., .false.) ! LP fly in meteo!!!
      cell_volume = lpSet%lpDyn(lp_dx,iP) * lpSet%lpDyn(lp_dy,iP) * lpSet%lpDyn(lp_dz,iP)

      cncTrn(1:lpSet%nSpeciesTrn) = lpSet%lpMassTrn(1:lpSet%nSpeciesTrn,iP) / cell_volume
      cncSL(1:lpSet%nSpeciesSL) = 0.
!      lpSet%lpMassTrn(1:lpSet%nSpeciesTrn,iP) = lpSet%lpMassTrn(:,iP) / cell_volume
      garb_array(1:lpSet%nSrcs,1:lpSet%nSpeciesTrn) = garb_array(1:lpSet%nSrcs,1:lpSet%nSpeciesTrn) / cell_volume

      ! Aerosol dynamics, adjoint ===============================================================
            
      if (seconds < 0) then

        do iTransf = 1, chemRules%nAerosolDynamics
          if(.not. fu_if_lagrangian_present(chemrules%iWhomToApplyAerDyn(iTransf)))cycle ! skip eulerian-only AD
          select case(chemrules%iAerosolDynTypes(iTransf))
            case(aerosol_dynamics_basic)
              cncAer(1:lpSet%nSpeciesAer) = lpSet%lpMassAer(:,iP) / cell_volume
!              lpSet%lpMassAer(1:lpSet%nSpeciesAer,iP) = lpSet%lpMassAer(:,iP) / cell_volume
              call transform_AerDynBasic(chemRules%rulesAerDynBasic, &
                                       & cncTrn(1:lpSet%nSpeciesTrn), &
                                        & cncSL(1:lpSet%nSpeciesSL), &
                                        & cncAer(1:lpSet%nSpeciesAer), &
!                                        &lpSet%lpMassTrn(:,iP), &
!                                       & lpSet%lpMassSL(:,iP), &
!                                       & lpSet%lpMassAer(:,iP), &
                                       & chemRules%low_cnc_trsh, &
                                       & garb_array(iSrc,:), &
                                       & chemRules%ChemRunSetup%mapVolume2NumberCnc, &
                                       & metdat, &
                                       & seconds, print_it)
              lpSet%lpMassAer(1:lpSet%nSpeciesAer,iP) = cncAer(:) * cell_volume
!              lpSet%lpMassAer(1:lpSet%nSpeciesAer,iP) = lpSet%lpMassAer(:,iP) * cell_volume

            case(aerosol_dynamics_simple)
              zenith_cos = fu_solar_zenith_angle_cos(lon, lat, now)
              call transform_AerDynSimple(cncTrn(1:lpSet%nSpeciesTrn), &
                                        & cncSL(1:lpSet%nSpeciesSL), &
                                        & null(), &! TL
                                        & chemRules%rulesAerDynSimple, &
                                        & metdat, seconds,zenith_cos)
            case(aerosol_dynamics_Mid_Atmosph)
              call transform_AerDynMidAtm(cncTrn(1:lpSet%nSpeciesTrn), &
                                        & cncSL(1:lpSet%nSpeciesSL), &
                                        & cncAer(1:lpSet%nSpeciesAer), &
                                        & garb_array(isrc,:), &
                                        & chemRules%rulesAerDynMidAtmosph, &
                                        & chemRules%low_cnc_trsh, &
                                        & metdat, &
                                        & seconds, &
                                        & lpSet%nSpeciesTrn, &
                                        & lpSet%spTransp, iP, int_missing, int_missing, &
                                        & print_it)
            case(aerosol_dynamics_VBS) !! No adjoint for lagrange
              call transform_AerDynVBS(cncTrn(1:lpSet%nSpeciesTrn), chemRules%rulesAerDynVBS, &
                                         & metdat, seconds, null())
            case(int_missing)

              continue

            case default
              call msg('Unknown aerosol dynamics:',chemrules%iAerosolDynTypes(itransf))
              call set_error('Unknown aerosol dynamics','transform_lagrangian_part')
              cycle
          end select  ! AerDyn type
        enddo    ! nAerosolDynamics
      end if  ! seconds < 0

      if (debug_level > 0 .and. seconds > 0) then
        call check_mass_vector(cncTrn(1:lpSet%nSpeciesTrn), &
!                                        & lpSet%lpMassTrn(:,iP), &
                             & garb_array(iSrc,:), &
                             & lpSet%spTransp, 'chem manager, before Lagr chemistry', &
                             & chemRules%low_cnc_trsh, &
                             & lpSet%nSpeciesTrn, iP, int_missing, int_missing, print_it)
      end if
            
      do iTransf = 1, chemRules%nTransformations
        if(.not. fu_if_eulerian_present(chemrules%iWhomToApplyTransform(iTransf)))cycle ! skip lagrangian-only transform
        select case(chemrules%iTransformTypes(itransf))
          case(transformation_passive)
            call transform_passive(cncTrn(1:lpSet%nSpeciesTrn), &
!                                        & lpSet%lpMassTrn(:,iP), &
                                 & chemRules%rulesPassive, &
                                 & metdat, nint(lpSet%lpDyn(lp_z,iP)), &
                                 & seconds,  print_it)

            case(transformation_pollen)
              call transform_pollen(cncTrn(1:lpSet%nSpeciesTrn), &
!                                        & lpSet%lpMassTrn(:,iP), &
                                   & chemRules%rulesPollen, &
                                   & metdat, &
                                   & seconds, print_it)

            case (transformation_sulphur_dmat)
              lat = fu_lat_geographical_from_grid(lpSet%lpDyn(lp_x,iP), lpSet%lpDyn(lp_y,iP), &
                                                & dispersion_grid)
              lon = fu_lon_geographical_from_grid(lpSet%lpDyn(lp_x,iP), lpSet%lpDyn(lp_y,iP), &
                                                & dispersion_grid)
              zenith_cos = fu_solar_zenith_angle_cos(lon, lat, now)

              ! DBG
              call transform_dmat(cncTrn(1:lpSet%nSpeciesTrn), &  ! handles also adjoint
                                    & cncSL(1:lpSet%nSpeciesSL), &
                                    & chemRules%rulesSulphurDMAT, &
                                    & garb_array, 0, 0, &
                                    & zenith_cos, &
                                    & now, &
                                    & lat, &
                                    & lon, &
                                    & seconds, null(), 0.0, 0.0, &
                                    & lpSet%spTransp, lpSet%nSpeciesTrn)

              !!transform_dmat(vSp, vSp_SL, rules, metdat_col, i3d, n3d, zenith_cos, now, lat, lon, timestep_sec, vtla, cell_volume, cell_area, species, nSpecies)
              
            case (transformation_acid_basic)
              lat = fu_lat_geographical_from_grid(lpSet%lpDyn(lp_x,iP), lpSet%lpDyn(lp_y,iP), &
                                                & dispersion_grid)
              lon = fu_lon_geographical_from_grid(lpSet%lpDyn(lp_x,iP), lpSet%lpDyn(lp_y,iP), &
                                                & dispersion_grid)
              zenith_cos = fu_solar_zenith_angle_cos(lon, lat, now)

              call transform_acid_Basic(cncTrn(1:lpSet%nSpeciesTrn), &
                                      & cncSL(1:lpSet%nSpeciesSL), &
!                                        & lpSet%lpMassTrn(:,iP), &
!                                      & lpSet%lpMassSL(:,iP), &
                                      & chemRules%rulesAcidBasic, &
                                      & metdat, &
                                      & seconds, &
                                      & garb_array(isrc,:), &
                                      & zenith_cos, &
                                      & lpSet%spTransp, &
                                      & chemRules%low_cnc_trsh, &
                                      & .false., & ! if report (ix == 100 .and. iy == 100 .and. i3d == 1))
                                      & iP, int_missing, int_missing, &
                                      & lat, lon, now, &
                                      & print_it)

                  
            case (transformation_radioactive)
              call transform_radioactive(cncTrn(1:lpSet%nSpeciesTrn), &
!                                        & lpSet%lpMassTrn(:,iP), &
                                       & chemRules%rulesRadioactive, &
                                       & metdat,&
                                       & seconds, print_it)
            case(int_missing)
              continue
            case default
              call msg('Unknown transformation:',chemrules%iTransformTypes(itransf))
              call set_error('Unknown transformation','transform_lagrangian_part')
              cycle
        end select
        if (error) cycle
      end do      ! iTransf
            
      if (debug_level > 0 .and. seconds > 0) then
        call check_mass_vector(cncTrn(1:lpSet%nSpeciesTrn), &
!                                        & lpSet%lpMassTrn(:,iP), &
                             & garb_array(iSrc,:), &
                             & lpSet%spTransp, 'chem manager, before Lagr AD', chemRules%low_cnc_trsh, &
                             & lpSet%nSpeciesTrn, iP, int_missing, int_missing, print_it)
      end if

      ! Aerosol dynamics, forward ===============================================================

      if (seconds > 0) then
        do iTransf = 1, chemRules%nAerosolDynamics
          if(.not. fu_if_lagrangian_present(chemrules%iWhomToApplyAerDyn(iTransf)))cycle ! skip eulerian-only transform
          select case(chemrules%iAerosolDynTypes(iTransf))
            case(aerosol_dynamics_basic)
              cncAer(1:lpSet%nSpeciesAer) = lpSet%lpMassAer(:,iP) /cell_volume
!              lpSet%lpMassAer(1:lpSet%nSpeciesAer,iP) = lpSet%lpMassAer(:,iP) /cell_volume
              call transform_AerDynBasic(chemRules%rulesAerDynBasic, &
                                       & cncTrn(1:lpSet%nSpeciesTrn), &
                                       & cncSL(1:lpSet%nSpeciesSL), &
                                       & cncAer(1:lpSet%nSpeciesAer), &
!                                        &lpSet%lpMassTrn(:,iP), &
!                                       & lpSet%lpMassSL(:,iP), &
!                                       & lpSet%lpMassAer(:,iP), &
                                       & chemRules%low_cnc_trsh, &
                                       & garb_array(isrc,:), &
                                       & chemRules%ChemRunSetup%mapVolume2NumberCnc, &
                                       & metdat, &
                                       & seconds, print_it)
              lpSet%lpMassAer(1:lpSet%nSpeciesAer,iP) = cncAer(:) * cell_volume
!              lpSet%lpMassAer(1:lpSet%nSpeciesAer,iP) = lpSet%lpMassAer(:,iP) * cell_volume

            case(aerosol_dynamics_simple)
              zenith_cos = fu_solar_zenith_angle_cos(lon, lat, now)
              call transform_AerDynSimple(cncTrn(1:lpSet%nSpeciesTrn), &
                                        & cncSL(1:lpSet%nSpeciesSL), &
                                        & null(), & 
                                        & chemRules%rulesAerDynSimple,  &
                                        & metdat, seconds, zenith_cos)

            case(aerosol_dynamics_Mid_Atmosph)
              call transform_AerDynMidAtm(cncTrn(1:lpSet%nSpeciesTrn), &
                                        & cncSL(1:lpSet%nSpeciesSL), &
                                        & cncAer(1:lpSet%nSpeciesAer), &
                                        & garb_array(isrc,:), &
                                        & chemRules%rulesAerDynMidAtmosph, &
                                        & chemRules%low_cnc_trsh, &
                                        & metdat, &
                                        & seconds, &
                                        & lpSet%nSpeciesTrn, lpSet%spTransp, &
                                        & iP, int_missing, int_missing, &
                                        & print_it)
                          
            case(aerosol_dynamics_VBS)
              call transform_AerDynVBS(cncTrn(1:lpSet%nSpeciesTrn), chemRules%rulesAerDynVBS, &
                                         & metdat, seconds, null())

            case(int_missing)
              continue

            case default
              call msg('Unknown aerosol dynamics:',chemrules%iAerosolDynTypes(itransf))
              call set_error('Unknown aerosol dynamics','transform_lagrangian_part')
              cycle
          end select
        enddo    ! nAerosolDynamics
      end if  ! seconds > 0

      if (debug_level > 0 .and. seconds > 0) then
        call check_mass_vector(cncTrn(1:lpSet%nSpeciesTrn), &
!                             & lpSet%lpMassTrn(:,iP), &
                             & garb_array(iSrc,:), &
                             & lpSet%spTransp, 'chem manager, after Lagr AD', chemRules%low_cnc_trsh, &
                             & lpSet%nSpeciesTrn, iP, int_missing, int_missing, print_it)
      end if

      if(error)then
        !$OMP CRITICAL(barkMassVector)
        call set_error('Trouble with chemistry','transform_lagrangian_part')
        call msg('iParticle,iSrc:',iP,iSrc)
!      endif
!      if(print_it)then
        call msg('Dump, x,y,z =', (/lpSet%lpDyn(lp_x,iP), lpSet%lpDyn(lp_y,iP), lpSet%lpDyn(lp_z,iP)/))
        call msg('longitude =',fu_lon_geographical_from_grid(lpSet%lpDyn(lp_x,iP), &
                                                           & lpSet%lpDyn(lp_y,iP), dispersion_grid))
        call msg('latitude =', fu_lat_geographical_from_grid(lpSet%lpDyn(lp_x,iP), &
                                                           & lpSet%lpDyn(lp_y,iP),dispersion_grid))
        call msg('start_time =',(/fu_year(now), fu_mon(now), fu_day(now), fu_hour(now), &
                                & fu_min(now), nint(fu_sec(now))/))
        call msg('end_time =',(/fu_year(now+fu_set_interval_sec(seconds)), &
                              & fu_mon(now+fu_set_interval_sec(seconds)), &
                              & fu_day(now+fu_set_interval_sec(seconds)), &
                              & fu_hour(now+fu_set_interval_sec(seconds)), &
                              & fu_min(now+fu_set_interval_sec(seconds)), &
                              & nint(fu_sec(now+fu_set_interval_sec(seconds)))/))
        do iSpecies = 1, meteo_input%nQuantities
          write(unit=chTmp,fmt=*)fu_quantity_short_string(meteo_input%quantity(iSpecies)), &
                                     & ' = ', metdat(iSpecies)
          call msg(chTmp)
        enddo
        call msg('Mass before & after:')
        do iSpecies = 1, lpSet%nSpeciesTrn
          write(unit=chTmp,fmt=*)fu_str(lpSet%spTransp(iSpecies)), ' = ' , &
                       & lpSet%lpMassTrn(iSpecies,iP) / cell_volume, &
                       & ' mole   ! ', &
                       & cncTrn(iSpecies)
                call msg(chTmp)
!        call msg('Mass before & after:' + fu_str(lpSet%spTransp(iSpecies)), &
!                                        & lpSet%lpMassTrn(iSpecies,iP) / cell_volume, &
!                                        & cncTrn(iSpecies))
        end do
        print_it = .false.
        !$OMP END CRITICAL(barkMassVector)
      endif

      lpSet%lpMassTrn(1:lpSet%nSpeciesTrn,iP) = cncTrn(1:lpSet%nSpeciesTrn) * cell_volume
!      lpSet%lpMassTrn(1:lpSet%nSpeciesTrn,iP) = lpSet%lpMassTrn(:,iP) * cell_volume
      garb_array(1:lpSet%nSrcs, 1:lpSet%nSpeciesTrn) = garb_array(1:lpSet%nSrcs, 1:lpSet%nSpeciesTrn) * cell_volume
    end do   ! iP
    !$OMP END DO

    call free_work_array(metdat)
    ! Collect the garbage
    !
    !$OMP CRITICAL(transf_maps_work)
    garbage(1:lpSet%nSrcs, 1:lpSet%nSpeciesTrn) = garbage(:,:) + &
                                                & garb_array(1:lpSet%nSrcs,1:lpSet%nSpeciesTrn)
    !$OMP END CRITICAL(transf_maps_work)
    call free_work_array(garb_array)
    call free_work_array(cncTrn)
    call free_work_array(cncAer)
    call free_work_array(cncSL)


    !$OMP END PARALLEL
    
  end subroutine transform_lagrangian_part




  !************************************************************************************

  subroutine transform_deposited(mapDryDep, mapWetDep, &
                               & met_buf, disp_buf, meteo_input, &
                               & pHorizInterpStruct, pVertInterpStruct, &
                               & ifHorizInterp, ifVertInterp,&
                               & chemRules, seconds, now)
    !
    ! Transformations of deposited stuff: so far, only for radioactive 
    !
    implicit none
    
    ! Improted parameters
    type(Tmass_map), intent(inout) :: mapDryDep, mapWetDep
    type(Tfield_buffer), pointer :: met_buf, disp_buf
    type(Tmeteo_input), intent(in) :: meteo_input
    type(THorizInterpStruct), pointer :: pHorizInterpStruct
    type(TVertInterpStruct), pointer :: pVertInterpStruct
    logical, intent(in) :: ifHorizInterp, ifVertInterp
    type(Tchem_rules), intent(in) :: chemRules
    type(silja_time), intent(in) :: now
    real, intent(in) :: seconds

    ! Local variables
    integer :: ix, iy, iSrc, iTransf, iSpecies, status
    real, dimension(1:max_quantities) :: metdat
    logical :: print_it

!call msg_warning('Skipping chemistry')
!return

    ! Garbage comes as an array. For parallelisation, we temporarily use 
    ! a real array which will be private for everyone.

    if (chemRules%nTransformations + chemRules%nAerosolDynamics == 0) return

    !
    ! The main cycle over the grid
    !

    !call msg('Total N before transformation:', get_total_n(mapTransport))

    !$OMP PARALLEL if (if_OMP_chemistry) DEFAULT(SHARED) PRIVATE(metdat, ix, iy, itransf, isrc, print_it)
    
    !$OMP DO
    do iy = 1, mapDryDep%ny
      do ix = 1, mapDryDep%nx
        if (error) cycle
        call fill_in_meteo_input(meteo_input, metdat, &
                               & met_buf, disp_buf, &
                               & ix, iy, 1, &
                               & pHorizInterpStruct, pVertInterpStruct, &  ! meteo to disp
                               & ifHorizInterp, ifVertInterp)
        do iSrc = 1, mapDryDep%nSrc
          do iTransf = 1, chemRules%nTransformations
            select case(chemrules%iTransformTypes(itransf))
              case(transformation_passive)
              case(transformation_pollen)
              case (transformation_sulphur_dmat)
              case (transformation_acid_basic)
              case(int_missing)
                  
              case (transformation_radioactive)
                !
                ! Radioactive decay is defined also for the deposited species
                !
                call transform_radioactive(mapDryDep%arM(:,isrc,1,ix,iy), &
                                         & chemRules%rulesRadioactive, &
                                         & metdat(:),&
                                         & seconds, print_it)
                call transform_radioactive(mapWetDep%arM(:,isrc,1,ix,iy), &
                                         & chemRules%rulesRadioactive, &
                                         & metdat(:),&
                                         & seconds, print_it)
              case default
                call msg('Unknown transformation:',chemrules%iTransformTypes(itransf))
                call set_error('Unknown transformation','transform_deposited')
                cycle
            end select
            if (error) cycle
          end do      ! iTransf
          if(error)then
            call set_error('Trouble with deposited-stuff chemistry','transform_deposited')
            call msg('ix,iy,iSrc:' + fu_str(ix) + ',' + fu_str(iy),iSrc)
          endif

        end do     ! iSrc
      end do    ! nx
    end do   ! ny
    !$OMP END DO


    !$OMP END PARALLEL

  end subroutine transform_deposited
    

  !***********************************************************************************

  subroutine make_wet_deposition_lagr()
    implicit none
    
    call set_error('Wet depostion not implemented', 'make_wet_deposition_lagr')
    return

  end subroutine make_wet_deposition_lagr


  !************************************************************************************
  !************************************************************************************
  !
  ! Global chemical rules
  !
  !************************************************************************************
  !************************************************************************************

  !*********************************************************************************

  subroutine set_chemistry_rules(nlTransf, nlStdSetup, rulesChemistry, ifOldFileFormat, if_lagr_present)
    !
    ! Initialises the basic chemical rules for the run
    !
    implicit none
    !
    ! Imported parameters
    type(Tsilam_namelist), intent(in) :: nlTransf, nlStdSetup
    type(Tchem_rules), intent(out) :: rulesChemistry
    logical, intent(in)  :: ifOldFileFormat
    logical, intent(in)  :: if_lagr_present
    !
    ! Local variables
    integer :: iTmp, jTmp, kTmp
    type(Tsilam_nl_item_ptr), dimension(:), pointer :: items
    logical :: ifOK
    !
    !ATTENTION. Order in Dynamics calls is fixed and follows these arrays:
    character(len=17), dimension(5), parameter :: chDynamics = &
                                                & (/'NONE             ', 'SIMPLE           ', &
                                                  & 'MIDDLE_ATMOSPHERE', 'BASIC            ', &
                                                  & 'VBS              '/)
    integer, dimension(5), parameter :: iDynamics = &
                                                & (/int_missing, aerosol_dynamics_simple, &
                                                  & aerosol_dynamics_Mid_Atmosph, aerosol_dynamics_basic, &
                                                  & aerosol_dynamics_VBS/)
    character(len=fnlen) :: strTmp
    character(len=*), parameter :: sub_name='set_chemistry_rules'

    nullify(items)

    rulesChemistry%rulesAerosol = fu_set_aerosol_rules(nlTransf)
    if(error)return
    
    allocate(rulesChemistry%rulesOpticDens, &
           & rulesChemistry%ChemRunSetup, &
           & rulesChemistry%rulesDeposition, stat=iTmp)
    if (iTmp /= 0) then
      call set_error('Allocate failed', sub_name)
      return
    end if

    rulesChemistry%iTransformTypes(:) = int_missing
    rulesChemistry%iWhomToApplyTransform(:) = int_missing
    rulesChemistry%iWhomToApplyAerDyn(:) = int_missing

    !
    ! 1. Include chemical transformations.
    !
    call get_items(nlTransf, 'transformation', items, rulesChemistry%nTransformations)
    do iTmp = 1, rulesChemistry%nTransformations
      
      if(index(fu_str_u_case(fu_content(items(iTmp))),'PASSIVE') == 1)then
        rulesChemistry%iTransformTypes(iTmp) = transformation_passive
        call set_chem_rules_passive(nlTransf, rulesChemistry%rulesPassive)
        
      elseif(index(fu_str_u_case(fu_content(items(iTmp))),'POLLEN') == 1)then
        rulesChemistry%iTransformTypes(iTmp) = transformation_pollen
        call set_chem_rules_pollen(nlTransf, rulesChemistry%rulesPollen)

      elseif(index(fu_str_u_case(fu_content(items(iTmp))),'DMAT_SULPHUR') == 1)then
        rulesChemistry%iTransformTypes(iTmp) = transformation_sulphur_dmat
        call set_chem_rules_sulphur_dmat(nlTransf, nlStdSetup, rulesChemistry%rulesSulphurDMAT)

      elseif(index(fu_str_u_case(fu_content(items(iTmp))),'ACID_BASIC') == 1)then
        rulesChemistry%iTransformTypes(iTmp) = transformation_acid_basic
        call set_chem_rules_acidBasic(nlTransf, nlStdSetup, rulesChemistry%rulesAcidBasic)

     ! Should be checked before CB4 
      elseif(index(fu_str_u_case(fu_content(items(iTmp))),'CB5_SOA') == 1)then
        rulesChemistry%iTransformTypes(iTmp) = transformation_cbm5_SOA
        call set_chem_rules_CBM5_SOA(nlTransf, rulesChemistry%rulesCBM5_SOA)
      elseif(index(fu_str_u_case(fu_content(items(iTmp))),'CB5_STRATO_SOA') == 1)then
        rulesChemistry%iTransformTypes(iTmp) = transformation_cbm5_strato_SOA
        call set_chem_rules_CBM5_strato_SOA(nlTransf, rulesChemistry%rulesCBM5_strato_SOA)
      elseif(index(fu_str_u_case(fu_content(items(iTmp))),'CB7_SOA') == 1)then
        rulesChemistry%iTransformTypes(iTmp) = transformation_cbm7_SOA
        call set_chem_rules_CBM7_SOA(nlTransf, rulesChemistry%rulesCBM7_SOA)
      elseif(index(fu_str_u_case(fu_content(items(iTmp))),'CB7_STRATO_SOA') == 1)then
        rulesChemistry%iTransformTypes(iTmp) = transformation_cbm7_strato_SOA
        call set_chem_rules_CBM7_strato_SOA(nlTransf, rulesChemistry%rulesCBM7_strato_SOA)

      elseif(index(fu_str_u_case(fu_content(items(iTmp))),'RADIOACTIVE') == 1)then
        rulesChemistry%iTransformTypes(iTmp) = transformation_radioactive
        call set_chem_rules_radioactive(nlTransf, rulesChemistry%rulesRadioactive)

      else
        call set_error('Transfomation not supported:' + fu_content(items(iTmp)), &
                     & sub_name)
        return

      endif   ! transformation
      !
      ! Now set the type of dynamics this transformation should be applied
      !
      if(ifOldFileFormat)then
        rulesChemistry%iWhomToApplyTransform(iTmp) = eulerian_flag
      else
        if(index(fu_str_u_case(fu_content(items(iTmp))),'LAGRANGIAN') > 0)then
          rulesChemistry%iWhomToApplyTransform(iTmp) = lagrangian_flag
        elseif(index(fu_str_u_case(fu_content(items(iTmp))),'EULERIAN') > 0)then
          rulesChemistry%iWhomToApplyTransform(iTmp) = eulerian_flag
        elseif(index(fu_str_u_case(fu_content(items(iTmp))),'HYBRID') > 0)then
          rulesChemistry%iWhomToApplyTransform(iTmp) = hybrid_flag
        else
          call set_error('Unknown type of dynamics in:' + fu_content(items(iTmp)),sub_name)
          call msg_warning('Dynamics must be LAGRANGIAN or EULERIAN or HYBRID')
          return
        endif
      endif
    end do  ! list of transformations

    !
    ! Aerosol dynamics. There can be nothing or something - but here we check for impossible combinations
    ! Note that the selected dynamics will be applied to both Lagrangian and Eulerian environments
    ! Later this limitation can be removed
    !
    rulesChemistry%iAerosolDynTypes(:) = int_missing
    call get_items(nlTransf, 'aerosol_dynamics', items, rulesChemistry%nAerosolDynamics)

    if(rulesChemistry%nAerosolDynamics <= 0)then
      !
      ! User does not want any aerosol dynamics. However, acid_basic and sulphur_dmat
      ! put some of their stuff to short-living species, so at least simple dynamics
      ! must be involved if these are in game
      !
      if(fu_quantity_in_quantities(transformation_sulphur_dmat, rulesChemistry%iTransformTypes) .or. &
       & fu_quantity_in_quantities(transformation_acid_basic, rulesChemistry%iTransformTypes))then
        call set_error('Acid_basic and sulphur_dmat transformations require aerosol dynamics', &
                     & sub_name)
        return
      endif
    else
      !
      ! Check the supported dynamics types: the namelist must have only them
      !
      ifOK = .false.
      do jTmp = 1, rulesChemistry%nAerosolDynamics
        do iTmp = 1, size(chDynamics)
          if(index(fu_str_u_case(fu_content(items(jTmp))),trim(chDynamics(iTmp))) > 0)then
            ifOK = .true.
            exit
          endif
        end do
        if(.not. ifOK)then
          call set_error('Unsupported aerosol dynamics:'+fu_content(items(jTmp)),sub_name)
          return
        endif
      end do
      
      !
      ! Find the right ones - for Lagrangian and Eulerian parts
      ! Note that the dynamics can order the species by filling-in the list of expected_species.
      ! If they are flexible - nothing to be written there.
      !
      !
      ! ATTENTION.
      ! Simple and Mid-Atmosphere dynamics are compatible in principle but their order is prescribed:
      ! Mid-Atm dynamics must be called first.
      !
      kTmp = 1
      do iTmp = 1, size(chDynamics)
        do jTmp = 1, rulesChemistry%nAerosolDynamics
          if(index(fu_str_u_case(fu_content(items(jTmp))),trim(chDynamics(iTmp))) > 0)then
            rulesChemistry%iAerosolDynTypes(kTmp) = iDynamics(iTmp)
            kTmp = kTmp + 1
          endif
        end do
      end do  ! cycle over supported aerosol dynamics
      !
      ! Now, having the dynamics calls in right order, initialise the stuff
      !
      do iTmp = 1, rulesChemistry%nAerosolDynamics
        select case (rulesChemistry%iAerosolDynTypes(iTmp))
          case(aerosol_dynamics_basic)
            call set_rules_AerDynBasic(nlTransf, rulesChemistry%rulesAerDynBasic)
            call init_AerDynBasic(rulesChemistry%rulesAerDynBasic, rulesChemistry%expected_species)
          case(aerosol_dynamics_VBS)
            call set_rules_AerDynVBS(nlTransf, rulesChemistry%rulesAerDynVBS)
            call init_AerDynVBS(rulesChemistry%rulesAerDynVBS, rulesChemistry%expected_species)
          case(aerosol_dynamics_simple)
            call set_rules_aerDynSimple(nlTransf, rulesChemistry%rulesAerDynSimple)
            call init_aerDynSimple(rulesChemistry%expected_species)
          case(aerosol_dynamics_Mid_Atmosph)
            call set_rules_AerDynMidAtm(nlTransf, rulesChemistry%rulesAerDynMidAtmosph)
            call init_AerDynMidAtm(rulesChemistry%rulesAerDynMidAtmosph, rulesChemistry%expected_species)
          case default
        end select  ! types of aerosol dynamics
        !
        ! Now set the type of dynamics this aerosol dynamics should be applied
        !
        if(ifOldFileFormat)then
          rulesChemistry%iWhomToApplyAerDyn(iTmp) = eulerian_flag
        else
          if(index(fu_str_u_case(fu_content(items(iTmp))),'LAGRANGIAN') > 0)then
            rulesChemistry%iWhomToApplyAerDyn(iTmp) = lagrangian_flag
          elseif(index(fu_str_u_case(fu_content(items(iTmp))),'EULERIAN') > 0)then
            rulesChemistry%iWhomToApplyAerDyn(iTmp) = eulerian_flag
          elseif(index(fu_str_u_case(fu_content(items(iTmp))),'HYBRID') > 0)then
            rulesChemistry%iWhomToApplyAerDyn(iTmp) = hybrid_flag
          else
            call set_error('Unknown type of dynamics in:' + fu_content(items(iTmp)),sub_name)
            call msg_warning('Dynamics must be LAGRANGIAN or EULERIAN or HYBRID')
            return
          endif
        endif   ! old or new format
      enddo  ! 1:nAerosolDynamics
    endif ! how many aerosol dynamics?

    if(rulesChemistry%nAerosolDynamics < 0) rulesChemistry%nAerosolDynamics = 0

    ! The optical rules are set later
    !
    call set_missing(rulesChemistry%rulesOpticDens)

    !-----------------------------------------------------------------------------------
    !
    ! Deposition rules are set as part of chemical ones
    !
    call set_deposition_rules(nlTransf, rulesChemistry%rulesDeposition, if_lagr_present)
    if(error)return

    ! Extra species. If not defined, no species added.
    call get_items(nlTransf, 'auxiliary_cocktail', items, rulesChemistry%nAuxCocktails)
    do iTmp = 1, rulesChemistry%nAuxCocktails
        rulesChemistry%auxCocktName(iTmp) = fu_content(items(iTmp))
    enddo
    !
    ! 
    !
    strTmp = fu_str_u_case(fu_content(nlStdSetup,'reference_4_low_mass_threshold'))
    select case(strTmp)
      case('EMISSION')
        rulesChemistry%LowMassThresh = LowMassThreshUseEmission
        call msg("LowMassThresh UseEmission")
      case('DEFAULT')
        rulesChemistry%LowMassThresh = LowMassThreshUseDefault
        call msg("LowMassThresh UseDefault")
      case('CONST')
        rulesChemistry%LowMassThresh = LowMassThreshUseConst
        call msg("LowMassThresh UseConst")
      case('')
        call msg("Default behaviour: LowMassThresh UseEmission") !!Backward-compatible
        rulesChemistry%LowMassThresh = LowMassThreshUseEmission
      case default
        call msg_warning('empty reference_4_low_mass_threshold, must be EMISSION or DEFAULT or CONST', &
                       & sub_name)
        call set_error("Strange reference_4_low_mass_threshold: "//trim(strTmp), sub_name)
        return
    end select

    ! For CB4 strato, initialize photolysis
    !
    if (fu_index(transformation_cbm5_SOA, rulesChemistry%iTransformTypes) > 0 &
      & .or. fu_index(transformation_cbm5_strato_SOA, rulesChemistry%iTransformTypes) > 0 &
      & .or. fu_index(transformation_cbm7_SOA, rulesChemistry%iTransformTypes) > 0 &
      & .or. fu_index(transformation_cbm7_strato_SOA, rulesChemistry%iTransformTypes) > 0) then
      rulesChemistry%need_photo_lut = .true.

      !Backward compactibility when using the text based photolysis LUT for CB5 that miss some CB7 reactions 
      if (fu_index(transformation_cbm7_SOA, rulesChemistry%iTransformTypes) > 0 &
        & .or. fu_index(transformation_cbm7_strato_SOA, rulesChemistry%iTransformTypes) > 0) then
         rulesChemistry%need_cb7_photo_lut = .true.
      end if

      !Check if one requires a dynamic albedo or a static one
      if (fu_str_u_case(fu_content(nlTransf,'use_dynamic_albedo')) == 'YES') then
         rulesChemistry%useDynamicAlbedo = .true.
         call msg('Photolysis rates will be calculated using dynamic (forecast) albedo from meteo!')
      else
         rulesChemistry%useDynamicAlbedo = .false.
         rulesChemistry%defaultStaticAlbedo = fu_content_real(nlTransf, 'default_static_albedo')
         if (rulesChemistry%defaultStaticAlbedo .eps. real_missing) then
            rulesChemistry%defaultStaticAlbedo = 0.3
            call msg('No default albedo found, using predefined value 0.3!') 
         elseif (.not. abs(rulesChemistry%defaultStaticAlbedo-0.5) <= 0.5) then
            call msg('Strange default_static_albedo, must be real [0..1]')
            call report(nlTransf)
            call set_error('default_static_albedo, must be real [0..1]',sub_name)
            return
         end if
         call msg('Photolysis rates will be calculated using albedo = ', rulesChemistry%defaultStaticAlbedo)
      end if 

      ! 
      strTmp = fu_content(nlStdSetup, 'photolysis_data_file')
      rulesChemistry%filename_photo_lut = fu_process_filepath(strTmp, must_exist=.true.)
      if (error) then
        call set_error("Error after photolysis_data_file = '"//trim(strTmp)//"'", sub_name)
        return
      endif
        
      if (strTmp(len(trim(strTmp))-1:len(trim(strTmp)))=='nc') then
         call msg('Using NetCDF version of photolysis LUT.')
         call init_photolysis_lut(rulesChemistry%filename_photo_lut)
         call msg('Memusage after init_photolysis_lut  kB', fu_system_mem_usage() )
      else
         call msg('Using text version of photolysis LUT.')
         call init_photolysis_lut_old(rulesChemistry%filename_photo_lut, rulesChemistry%need_cb7_photo_lut)         
         call msg('Memusage after init_photolysis_lut_old  kB', fu_system_mem_usage() )
      end if
      if (error) then
        call set_error("Error after init_photolysis_lut", sub_name)
        return
      endif
      

      strTmp = fu_str_u_case(fu_content(nlTransf,'photolysis_affected_by_aod'))
      if( strTmp == 'YES') then
        strTmp = fu_content(nlTransf,'photolysis_AOD_wavelength')
        if (trim(strTmp) == "") then
          call msg("Using default photolysis_AOD_wavelength")
          strTmp = "550 nm"
        endif
        rulesChemistry%photoAODwavelength = fu_set_named_value(strTmp)
        call msg("photolysis_AOD_wavelength, nm", rulesChemistry%photoAODwavelength*1e9)
        rulesChemistry%ifPhotoAOD = .True.
        call msg("photolysis_affected_by_aod = YES")
      elseif (strTmp == 'NO') then
        rulesChemistry%ifPhotoAOD = .False.
        rulesChemistry%photoAODwavelength = real_missing
        call msg("Photolysis ignores aerosols: photolysis_affected_by_aod = NO")
      else
         call msg("Usage: photolysis_affected_by_aod = (YES|NO)")
         call set_error("Unknown photolysis_affected_by_aod value: '"//trim(strtmp)//"'", sub_name)
      endif

      strTmp = fu_str_u_case(fu_content(nlTransf,'photolysis_affected_by_o3col'))
      if(  strTmp == 'YES' .or.  strTmp == 'MASS_MAP') then !! Backward compatible
        rulesChemistry%PhotoO3col = mass_map
        call msg("photolysis_affected_by_o3col = MASS_MAP") 
      elseif (strTmp == 'METEO') then
        rulesChemistry%PhotoO3col = meteo_column
        call msg("photolysis_affected_by_o3col = METEO") 
      elseif  ((strTmp == 'STANDARD_ATMOSPHERE') .or. (strTmp == '') .or. (strTmp == 'NO')) then
        rulesChemistry%PhotoO3col = standard_atmosphere
        call msg("photolysis_affected_by_o3col = STANDARD_ATMOSPHERE") 
      else
        call msg("Usage: photolysis_affected_by_o3col = (MASS_MAP|METEO|STANDARD_ATMOSPHERE)")
        call set_error("Unknown photolysis_affected_by_o3col value: '"//trim(strtmp)//"'", sub_name)
      end if

      if (fu_str_u_case(fu_content(nlTransf,'cloud_model_for_photolysis')) == 'SIMPLE_CLOUD') then
        rulesChemistry%cloud_model_for_photolysis = simple_cloud
        call msg("Simple water cloud model for photolysis")
      else if (fu_str_u_case(fu_content(nlTransf,'cloud_model_for_photolysis')) == 'DETAILED_CLOUD') then
        rulesChemistry%cloud_model_for_photolysis = detailed_cloud
        call msg("Detailed water cloud model for photolysis")
      else if (fu_str_u_case(fu_content(nlTransf,'cloud_model_for_photolysis')) == 'FAKE_CLOUD') then
        rulesChemistry%cloud_model_for_photolysis = fake_cloud
        call msg("Fake water cloud model for photolysis")
      end if
    else
      rulesChemistry%cloud_model_for_photolysis = int_missing
      rulesChemistry%PhotoO3col = int_missing
      rulesChemistry%ifPhotoAOD = .False.
      rulesChemistry%photoAODwavelength = real_missing

      rulesChemistry%need_photo_lut = .false.
    end if

    strTmp = fu_str_u_case(fu_content(nlTransf,'adjust_cell_volume_for_ones'))
    if(  strTmp == 'YES') then !! Backward compatible
      rulesChemistry%ifOnesAdjust = .True.
      call msg("Using ONES to adjust air density for chemistry")
    endif
    call msg('Memusage at the end of set_chemistry_rules kB', fu_system_mem_usage() )

    rulesChemistry%defined = silja_true

  end subroutine set_chemistry_rules


  !*********************************************************************************

  subroutine set_chemrules_missing(chemrules)
    implicit none
    type(Tchem_rules), intent(out) :: chemrules
    
    call set_missing(chemrules%rulesAerosol)
    nullify(chemrules%rulesOpticDens, chemrules%chemRunSetup, chemrules%rulesDeposition,&
          & chemrules%low_mass_trsh)
    chemrules%ifLowMassThreshAllocated = .false.
    chemrules%defined = silja_false

  end subroutine set_chemrules_missing


  !*********************************************************************************

  subroutine set_low_mass_threshold(chemRules, &
                                  & src, &
                                  & transport_species, emission_species, &
                                  & nspecies_transport, &
                                  & residence_interval, &
                                  & period_to_compute, &
                                  & timestep, &
                                  & iComputationAccuracy, &
                                  & earliest_start, &
                                  & ifForwardRun, ifFromEmission, & ! frw/adj and emis/observations
                                  & DA_RMSE_species, nDA_ObservationPoints, &
                                  & ifDefineLagrangianParticle)
    type(Tchem_rules), intent(inout) :: chemRules
    type(silam_source), intent(in) :: src
    type(silam_species), dimension(:), pointer :: transport_species, emission_species
    integer, intent(in) :: nspecies_transport, iComputationAccuracy
    integer, intent(in) :: nDA_ObservationPoints
    type(silja_interval), intent(in) :: residence_interval, period_to_compute, timestep
    type(silja_time), intent(in) :: earliest_start
    real, dimension(:), intent(in) :: DA_RMSE_species
    logical, intent(in) :: ifForwardRun, ifFromEmission, ifDefineLagrangianParticle

    ! Local variables
    integer :: i, istat
    real :: fTmp
    real(8), dimension(max_species) :: amounts_r8
    real, dimension(max_species) :: amounts_my, amounts_all
    !
    ! Attention! 
    ! The sub can be called several times in case of data assimilation. Careful with memory
    ! allocation and unnecesary repeating of some calculations.
    !
    if(.not. chemrules%ifLowMassThreshAllocated)then
      !
      ! Allocate memory, calculate thresholds, store them to thresholds_saved array.
      !
      ! But first, a stupidity test
      !
      allocate(chemrules%low_mass_trsh_frw(nspecies_transport), &
             & chemrules%low_cnc_trsh_frw(nspecies_transport), &
             & chemrules%low_mass_trsh_adj(nspecies_transport), &
             & chemrules%low_cnc_trsh_adj(nspecies_transport), &
             & stat=istat)
      if(fu_fails(istat == 0, 'Allocate failed', 'set_low_mass_threshold'))return
      chemrules%ifLowMassThreshAllocated = .true.
      chemrules%low_cnc_trsh_frw = -1.0
      chemrules%low_mass_trsh_frw = -1.0
      chemrules%low_cnc_trsh_adj = -1.0
      chemrules%low_mass_trsh_adj = -1.0
      amounts_r8(:) = 0.0
      amounts_my(:) = 0.0
      amounts_all(:) = 0.0

      !      chemrules%low_mass_trsh_frw(:) = 1e-23
      !chemrules%low_cnc_trsh_frw(:) = 1e-37

      if(ifDefineLagrangianParticle)then
        allocate(chemrules%mass_lagr_particle(nspecies_transport), stat=istat)
        if(fu_fails(istat == 0, 'Lagrangian allocation failed', 'set_low_mass_threshold'))return
        chemrules%mass_lagr_particle = -1.0
      end if
    endif  ! .not. ifLowMassThreshAllocated

    !
    ! Having space allocated, get the required threshold
    !
    if(ifForwardRun)then
      if(chemrules%low_mass_trsh_frw(1) < 0)then   ! not available, calculate
        call calculate_thresholds(chemrules%low_cnc_trsh_frw, chemrules%low_mass_trsh_frw)
        if(error)return
      endif
    else
      if(chemrules%low_mass_trsh_adj(1) < 0)then   ! not available, calculate

        call calculate_thresholds(chemrules%low_cnc_trsh_adj, chemrules%low_mass_trsh_adj)
        if(error)return
        
        ! Extrapolation: in da-runs, some thresholds aree not available since species are not observed
        ! get the scaling for observed species and extrapolate it
        fTmp = 0.0
        do i = 1, nSpecies_transport
          if(chemrules%low_cnc_trsh_adj(i) > 0.0) then
            fTmp = max(fTmp, chemrules%low_cnc_trsh_frw(i) / chemrules%low_cnc_trsh_adj(i))
          end if
        end do
        ! and now use it for missing components
        do i = 1, nSpecies_transport
          if(chemrules%low_cnc_trsh_adj(i) == 0.0) then
              chemrules%low_cnc_trsh_adj(i) = chemrules%low_cnc_trsh_frw(i) / fTmp
              chemrules%low_mass_trsh_adj(i) = chemrules%low_mass_trsh_frw(i) / fTmp
            call msg('Low-concentration threshold by scaling, ' // fu_substance_name(transport_species(i)), &
                   & chemrules%low_cnc_trsh_adj(i))
           endif
        end do
      endif
      
    endif  ! ifForwardRun

    call point_low_mass_thresholds(chemrules, ifForwardRun)

    ! No matter how the thresholds were calculated, there must be no zero or negative thresholds
    !
    do i = 1, nSpecies_transport
      if(.not. chemrules%low_cnc_trsh(i) > 0.0)then
        call msg('Non-positive low-cnc threshold for species:'+fu_str(i), &
                                                     & chemrules%low_cnc_trsh(1:nSpecies_transport))
        call set_error('Not all low-concentration thresholds are positive','set_low_mass_threshold')
        return
      endif
    end do
    !
    ! Report the thresholds
    !
    if(ifForwardRun)then
      call msg('Low-concentration thresholds from emission data:')
    else
      call msg('Low-concentration thresholds from model-measurement discrepancy:')
    endif
    do i = 1, nspecies_transport
      call msg(fu_substance_name(transport_species(i)) + ':', chemrules%low_cnc_trsh(i))
    end do
    


    CONTAINS

    !=======================================================================================

    subroutine calculate_thresholds(pThresholdsCnc, pThresholdsMass)
      !
      ! Does the actual threshold calculation
    
      implicit none
      
      ! Imported parameter
      real, dimension(:), intent(inout) :: pThresholdsCnc, pThresholdsMass
      
      ! Local variables
      integer :: i
      real :: fCellSize
      real, parameter :: typical_cnc_factor = 1e-3
      logical :: ifOk
      
      fCellSize = fu_cell_size(wholeMPIdispersion_grid, fs_wholeMPIdispersion/2)
      ! No need to touch sources or do exchange at all
      if (chemrules%LowMassThresh == LowMassThreshUseConst) then
        pThresholdsCnc(1:nspecies_transport) = fLowMassThreshConstant / (fCellSize * 100.)

        pThresholdsMass(1:nspecies_transport) = pThresholdsCnc(1:nspecies_transport) * fCellSize * 100.0
        return
      endif
      !
      ! Stuff an be injected either from emission sources or from model-measurement discrepancy
      !
      if(ifFromEmission)then
        !
        ! For each transport species:
        ! 1. try to find the amount released from inventory sources, compute threshold, OR
        ! 2. try to get typical concentration from dynamic sources, compute threshold  OR
        ! 3. if both are available, use the smaller one, OR
        ! 4. if neither are available, use one from materials
        !
        ! 1. try to find the amount released from inventory sources, compute threshold
        !    note that it can be forbidden if we want default values
        !
        amounts_r8 = 0.0

        if ( nspecies_transport > max_species) then
          !! No point to calculate anything from emission, so just crash if too many
          call msg_warning("nspecies_transport > max_species and emission is used as reference", &
                    & 'set_low_mass_threshold')
          call msg("Consider using 'reference_4_low_mass_threshold = CONST'")
          call set_error("nspecies_transport > max_species", 'set_low_mass_threshold')
          return
        endif
        
        if(chemrules%LowMassThresh == LowMassThreshUseEmission)then
          call msg ("calling amounts_from_src_species_unit" )
          call amounts_from_src_species_unit(src, transport_species, nspecies_transport, &
                                           & amounts_r8, &
                                           & earliest_start, fu_abs(period_to_compute), &
                                           & emission_species, &
                                           & chemRules%ChemRunSetup%refEmis2Transp_mass)
          if(error)return

          if (smpi_global_tasks > 1) then
            call msg("Exchanging emitted amounts")
            amounts_my(nspecies_transport+1) = real(fu_nbr_of_disp_grd_cells(src))!  exchange it as well
            amounts_my(1:nspecies_transport) = real(amounts_r8(1:nspecies_transport))
            call  smpi_allreduce_add(amounts_my(1:nspecies_transport+1), &
                                   & amounts_all(1:nspecies_transport+1), &
                                   & smpi_adv_comm, ifOk)
            if (fu_fails(ifOk, "Amonts exchange failed","calculate_thresholds" )) return
          else
            amounts_all(1:nspecies_transport) = real(amounts_r8(1:nspecies_transport))
            amounts_all(nspecies_transport+1) = real(fu_nbr_of_disp_grd_cells(src))
          endif
          call msg("amounts_my(i)", amounts_my(1:nspecies_transport+1))
          call msg("amounts_all(i)", amounts_all(1:nspecies_transport+1))
          call msg("amounts_from_src_species_unit earliest_start: "+fu_str(earliest_start) )
          call msg("amounts_from_src_species_unit fu_abs(period_to_compute):"+ fu_str(fu_abs(period_to_compute)))
          call msg("amounts_from_src_species_unit end: "+fu_str(earliest_start + fu_abs(period_to_compute)) )
          call msg("nx_wholeMPIdispersion, ny_wholeMPIdispersion, fs_wholeMPIdispersion", (/nx_wholeMPIdispersion, ny_wholeMPIdispersion, fs_wholeMPIdispersion/))
          call msg("fCellSize,", fCellSize)

          do i = 1, nspecies_transport
            if(amounts_all(i) > 0) pThresholdsCnc(i) = &
                       & fu_compute_thresh_for_release(amounts_all(i), &
                                                & nint(amounts_all(nspecies_transport+1)), & !& fu_nbr_of_disp_grd_cells(src),&
                                                     & fu_abs(residence_interval), &
                                                     & fu_abs(period_to_compute), &
                                                     & fu_abs(timestep), &
                                                     & nx_wholeMPIdispersion, ny_wholeMPIdispersion, nz_dispersion, &
                                                     & fCellSize, &
                                                     & 1000.0, & ! layer thickness
                                                     & iComputationAccuracy)
          end do

        endif  ! rulesChemistry%ifLowMassThreshUseEmission

        ! 2. try to get typical concentration from dynamic sources, compute threshold  OR
        ! 3. if both are available, use the smaller one, OR
        !
        amounts_my(:) = 0.0
        call typical_cnc_from_src_species_unit(src, transport_species, nspecies_transport, amounts_my)
!        ! Do we need an exchange here????
!        if (smpi_global_tasks > 1) then
!          amounts_my(1:nspecies_transport) = real(amounts_r8(1:nspecies_transport))
!          call  smpi_allreduce_add(amounts_my(1:nspecies_transport), &
!                                 & amounts_all(1:nspecies_transport), &
!                                 & smpi_adv_comm, ifOk)
!          if (fu_fails(ifOk, "cnc exchange failed","calculate_thresholds" )) return
!        else
          amounts_all(1:nspecies_transport) = amounts_my(1:nspecies_transport)
!        endif

        do i = 1, nspecies_transport
          if (.not. (amounts_all(i) .eps. real_missing)) then
            if (pThresholdsCnc(i) > 0) then
              pThresholdsCnc(i) = min(pThresholdsCnc(i), typical_cnc_factor * amounts_all(i))
            else
              pThresholdsCnc(i) = amounts_all(i) * typical_cnc_factor
            end if
          end if
        end do

        ! 4. if neither are available, use one from materials
        !
        do i = 1, nspecies_transport
          if (pThresholdsCnc(i) < 0) then
            pThresholdsCnc(i) = fu_low_conc_threshold_material(fu_material(transport_species(i)))
            !!! This has been done explicitly now. Materials cleaned from that nonsense now.
            !!! The whole sub to be removed eventually
            call set_error("Use concentration as mass", 'calculate_thresholds')
            if (pThresholdsCnc(i) .eps. real_missing) pThresholdsCnc(i) = -1.0
            if (error) exit
          end if
        end do
        

        pThresholdsMass(1:nspecies_transport) = pThresholdsCnc(1:nspecies_transport) * fCellSize * 100.0

        


        if (.not. all(pThresholdsCnc > 0)) then
          call set_error('Not all low mass thresholds set', 'set_low_mass_threshold')
        end if
      else
        !
        ! Threshold comes from model-measurement discrepancy
        !
        do i = 1, nSpecies_transport
          pThresholdsCnc(i) = &
                       & fu_compute_thresh_for_release(DA_RMSE_species(i), &
                                                     & nDA_ObservationPoints, &
                                                     & fu_abs(residence_interval), &
                                                     & fu_abs(period_to_compute), &
                                                     & fu_abs(timestep), &
                                                     & nx_dispersion, ny_dispersion, nz_dispersion, &
                                                     & fCellSize, &
                                                     & 1000.0, & ! layer thickness
                                                     & iComputationAccuracy)
          amounts_r8(i) = DA_RMSE_species(i)   ! for the case of Lagrangian particles
          pThresholdsMass(i) = pThresholdsCnc(i) * fCellSize * 100.0
        end do
      endif  ! if threshold comes from emission or mdl-meas discrepancy

      ! Final step: having the low mass threshold, determine the initial mass of each species in 
      ! the lagrangian particle.
      ! Algorithm to try:
      ! Low-mass threshold uniformly distributed over the whole grid gives global minimal 
      ! noticeable mass. It is to be distributed over lagrangian particles taking into account
      ! typical cnc non-uniformity factor
      !
      if(ifDefineLagrangianParticle)then
        iStat = fu_number_of_lagr_particles(iComputationAccuracy)
        call msg('Approximate Mass in a single Lagrangian particle:')
        do i = 1, nspecies_transport
call msg('chemrules%low_mass_trsh(i)',pThresholdsMass(i))
call msg('nx*ny*nz', nx_dispersion * ny_dispersion * nz_dispersion)
call msg('min(1.,(fu_abs(residence_interval) / fu_abs(period_to_compute)))', min(1.,(fu_abs(residence_interval) / fu_abs(period_to_compute))))
call msg('accuracy, nop',iComputationAccuracy, iStat )
          if(amounts_r8(i) > 0)then
            chemRules%mass_lagr_particle(i) = fu_lagr_part_mass_for_release(real(amounts_r8(i)), &
                                                   & fu_nbr_of_disp_grd_cells(src),&
                                                   & fu_abs(residence_interval), &
                                                   & fu_abs(period_to_compute), &
                                                   & fu_abs(timestep), &
                                                   & iStat)
          else
            chemRules%mass_lagr_particle(i) = 1.0  ! anything not too stupid
          endif
          call msg(fu_substance_name(transport_species(i)) + ':', chemRules%mass_lagr_particle(i))
        end do
      endif  ! lagrangian defined
    
    end subroutine calculate_thresholds
    
  end subroutine set_low_mass_threshold


  !  ****************************************************************************** 
   
  subroutine point_low_mass_thresholds(chemrules, ifForward)
    ! 
    ! Point the low mass thresholds to adjoint/forward values, asseming these are already
    ! calculated.
    implicit none
    type(Tchem_rules), intent(inout) :: chemrules
    logical, intent(in) :: ifForward
    character(len=*), parameter :: subname = 'point_low_mass_thresholds'

    if(fu_fails(fu_true(chemrules%defined),'Chemistry rules not defined', subname))return

    if (ifforward) then
      if (fu_fails(chemrules%ifLowMassThreshAllocated, 'low_cnc_trsh_<all> not associated', subname)) return
      if (fu_fails(all(chemrules%low_cnc_trsh_frw > 0), 'low_cnc_trsh_frw < 0', subname)) return
      if (fu_fails(all(chemrules%low_mass_trsh_frw > 0), 'low_mass_trsh_frw < 0', subname)) return
      chemrules%low_cnc_trsh => chemrules%low_cnc_trsh_frw
      chemrules%low_mass_trsh => chemrules%low_mass_trsh_frw
    else
      if (fu_fails(chemrules%ifLowMassThreshAllocated, 'low_cnc_trsh_<all> not associated', subname)) return
      if (fu_fails(all(chemrules%low_cnc_trsh_adj > 0), 'low_cnc_trsh_adj < 0', subname)) return
      if (fu_fails(all(chemrules%low_mass_trsh_adj > 0), 'low_cnc_trsh_adj < 0', subname)) return
      chemrules%low_cnc_trsh => chemrules%low_cnc_trsh_adj
      chemrules%low_mass_trsh => chemrules%low_mass_trsh_adj
    end if

  end subroutine point_low_mass_thresholds

  
  !*******************************************************************

  logical function fu_low_mass_thres_defined(chemrules, ifforward) result(defined)
    implicit none
    type(Tchem_rules), intent(inout) :: chemrules
    logical, intent(in) :: ifForward
    character(len=*), parameter :: subname = 'point_low_mass_thresholds'

    if (fu_fails(fu_true(chemrules%defined),'Chemistry rules not defined', subname))return

    if (ifforward) then
      if (.not. chemrules%ifLowMassThreshAllocated)then
        defined = .false.
      else
        defined = chemrules%low_mass_trsh_frw(1) > 0
      end if
    else
      if (.not. chemrules%ifLowMassThreshAllocated) then
        defined = .false.
      else
        defined = chemrules%low_mass_trsh_adj(1) > 0
      end if
    end if
  end function fu_low_mass_thres_defined

  !*******************************************************************
  
  integer function fu_number_of_lagr_particles(iAccuracy)
    !
    ! Determines the number of particles used in the Lagrangian simulations
    !
    implicit none
    
    ! Imported parameter
    integer, intent(in) :: iAccuracy
    
    if(iAccuracy > -10 .and. iAccuracy < 20)then
      fu_number_of_lagr_particles = nint(100000 * 3.0**(iAccuracy - 5))
    else
      call msg('Strange accuracy given: ', iAccuracy)
      call set_error('Strange accuracy given: ','fu_number_of_lagr_particles')
      fu_number_of_lagr_particles = int_missing
    endif
    
  end function fu_number_of_lagr_particles


  !*******************************************************************
  subroutine  init_chemisryStuff (nSrc, nSpTr, nSpAer,nSpSl,nReact,nMetdat,nz )
    ! Just allocates necessary space
    implicit none

    ! Imported parameter
    integer, intent(in) :: nSrc, nSpTr, nSpAer,nSpSl,nReact,nMetdat,nz

    ! Local variables
    integer :: iStat, iStatP
    integer :: nthreads, ithread
    character(len=*), parameter :: subname = 'init_chemistryStuff'

    if(ChemStuff%defined == silja_true)then
      call set_error('pChemicalRunSetup structure is already allocated',subname)
      return
    endif
    nthreads = 1
    ithread = 0

    call msg("Allocating ChemStuff%arrStuff, memusage (kB)", fu_system_mem_usage())
    !
    ! Allocate chemical stuff
    !
    !$OMP PARALLEL if (if_OMP_chemistry) DEFAULT(NONE) &
    !$OMP SHARED(nthreads,iStat, ChemStuff, &
    !$OMP & nSrc, nSpTr, nSpAer,nSpSl,nReact,nMetdat,nz) &
    !$OMP & PRIVATE(ithread, istatP)

    !$OMP MASTER
    !$ nthreads = omp_get_num_threads()
      allocate(ChemStuff%arrStuff(0:nthreads-1), stat=iStat)
      if (iStat/=0) call set_error('Failed ChemStuff%arrStuff allocation', subname)
    !$OMP END MASTER
    !$OMP BARRIER
    !$ ithread = omp_get_thread_num()
    if (iStat==0) then
       allocate( &
         & ChemStuff%arrStuff(ithread)%garb_array(1:nSrc, 1:nSpTr), &
         & ChemStuff%arrStuff(ithread)%cncTrn(1:nSpTr, 1:nSrc), &
         & ChemStuff%arrStuff(ithread)%cncAer(1:nSpAer), &
         & ChemStuff%arrStuff(ithread)%cncSL(1:nSpSl), &
         & ChemStuff%arrStuff(ithread)%photorates(1:maxPhotoIndex,1:nz), &
         & ChemStuff%arrStuff(ithread)%aodext(1:nz), &
         & ChemStuff%arrStuff(ithread)%aodscat(1:nz), &
         & ChemStuff%arrStuff(ithread)%o3column(1:nz) , &
         & ChemStuff%arrStuff(ithread)%numconc(1:nz) , & !! Only first source
         & ChemStuff%arrStuff(ithread)%pwc_col(1:nz) , &
         & ChemStuff%arrStuff(ithread)%soot_col(1:nz) , &
         & ChemStuff%arrStuff(ithread)%tau_above_bott(1:nz) , &
         & ChemStuff%arrStuff(ithread)%metdat(1:nMetdat, 1:nz), &!Should be :meteo_input%nQuantities
         & ChemStuff%arrStuff(ithread)%reactRates(1:nReact,1:nSrc), &
         & stat=iStatP)
       if (iStatP ==0) then
          ChemStuff%arrStuff(ithread)%photorates(1:maxPhotoIndex,1:nz) = F_NAN  !Should break if not initialized
          ChemStuff%arrStuff(ithread)%reactRates(1:nReact,1:nSrc) = F_NAN
       else
          !$OMP CRITICAL (BARK_ALLOC)
          call set_error("Failed ChemStuff%arrStuff("//trim(fu_str(iThread))//") allocation", subname)
          !$OMP END CRITICAL (BARK_ALLOC)
       endif
    endif
    !$OMP END PARALLEL
    if (.not. error) ChemStuff%defined = silja_true
    call msg("Allocating ChemStuff%arrStuff done for numthreads, memusage (kB)", nthreads, fu_system_mem_usage())
    
  end subroutine init_chemisryStuff

  !*************************************************************************************************

  subroutine init_chemicalRunSetup(nSpeciesSet, ChemicalRunSetup)
    !
    ! Just allocates necessary space
    !
    implicit none

    ! Imported parameter
    integer, intent(in) :: nSpeciesSet
    type(TChemicalRunSetup), intent(out) :: ChemicalRunSetup

    ! Local variables
    integer :: iStat

    if(ChemicalRunSetup%defined == silja_true)then
      call set_error('pChemicalRunSetup structure is already allocated','init_chemicalRunSetup')
      return
    endif

!    allocate(ChemicalRunSetup%iSpeciesTypes(nSpeciesSet), &
!           & ChemicalRunSetup%indChemical(nSpeciesSet), &
!           & ChemicalRunSetup%indEmisSpecies(nSpeciesSet), &
!           & ChemicalRunSetup%indTranspSpecies(nSpeciesSet), &
!           & ChemicalRunSetup%indOptDnsSpecies(nSpeciesSet), stat=iStat)
!    if(iStat /= 0)then
!      call set_error('Failed to allocate pChemicalRunSetup','init_chemicalRunSetup')
!      return
!    endif
!
!    ChemicalRunSetup%iSpeciesTypes(1:nSpeciesSet) = int_missing
!    ChemicalRunSetup%indChemical(1:nSpeciesSet) = int_missing
!    ChemicalRunSetup%indEmisSpecies  (1:nSpeciesSet) = int_missing
!    ChemicalRunSetup%indTranspSpecies(1:nSpeciesSet) = int_missing
!    ChemicalRunSetup%indOptDnsSpecies(1:nSpeciesSet) = int_missing

    ChemicalRunSetup%defined = silja_true
    
  end subroutine init_chemicalRunSetup

  
  !*******************************************************************************
  
  subroutine data_for_photolysis_and_cld_model(mapTransport, chemRules, indO3, ind_soot, &
                                             & frac_soot, n_soot, density, diam)
    !
    ! Catches the index of ozone in the transport species and counts soot-related aerosols
    !
    implicit none

    ! Imported parameters
    type(Tmass_map), intent(in) :: mapTransport
    type(Tchem_rules), intent(in) :: chemRules
    integer, intent(out) :: indO3
    integer, dimension(:), intent(out) :: ind_soot
    real, dimension(:), intent(out) :: frac_soot, density, diam
    integer, intent(out) :: n_soot

    ! Local parameter
    integer, parameter :: max_opt_subst = 5 !!! So far 3 is max number_of_reference_subst_in_mixture in silam_chemicals_95_OC.dat
    logical, parameter :: if_soot_affects_photolysis = .true.
    ! Local variables
    real, dimension(:), pointer :: fractions_opt_subst
    character(len=substNmLen), dimension(max_opt_subst) :: names_opt_subst
    integer :: iSpecies, iSubst, is, n_opt_subst
    character(len=*), parameter :: sub_name='data_for_photolysis_and_cld_model'
    
    ! ozone needed?
    if (chemRules%need_photo_lut) then
      do iSpecies = 1, mapTransport%nSpecies
        if(trim(fu_str_u_case(fu_name(fu_material(mapTransport%species(iSpecies))))) == 'O3')then
          indO3 = iSpecies
          exit
        endif
      end do
      if(fu_fails(indO3 /= int_missing,'Undefined ozone index: Needed for photolysis LUT', sub_name))return
    else
      indO3 = int_missing
    end if
    !
    ! Store aerosol particle features
    !
    diam(:) = 0.0
    density(:) = real_missing

    do iSpecies = 1, mapTransport%nSpecies
      diam(iSpecies) = fu_nominal_d(mapTransport%species(iSpecies))
      density(iSpecies) = fu_density(mapTransport%species(iSpecies))
    end do
    !
    ! Find soot-referring particles (those, which have soot in referece optical species)
    !
    ind_soot(:) = int_missing
    frac_soot(:) = 0.0
    n_soot = 0
    if (if_soot_affects_photolysis) then
      fractions_opt_subst => fu_work_array(mapTransport%nSpecies)
      is = 1
      do iSpecies = 1, mapTransport%nSpecies
        n_opt_subst = fu_n_opt_subst(fu_material(mapTransport%species(iSpecies)))
        if (n_opt_subst > 0) then
          if (n_opt_subst > max_opt_subst) then
              call set_error("n_opt_subst > max_opt_subst in chemicals", sub_name)
              return
          endif
          names_opt_subst(1:n_opt_subst) = fu_names_opt_subst(fu_material(mapTransport%species(iSpecies)))
          fractions_opt_subst(1:n_opt_subst) = fu_fractions_opt_subst(fu_material(mapTransport%species(iSpecies)))
          do iSubst = 1, n_opt_subst
            if (trim(names_opt_subst(iSubst)) == 'soot') then
              ind_soot(is) = iSpecies
              frac_soot(is) = fractions_opt_subst(iSubst)
              is = is + 1
            end if
          end do  ! n_opt_subst
        end if  ! n_opt_subst > 0
      end do  ! transport species
      call free_work_array(fractions_opt_subst)
      n_soot = is - 1
    end if   ! if_soot_affects_photolysis

  end subroutine data_for_photolysis_and_cld_model


  !=====================================================================================

  function fu_low_mass_thresholds(chemRules) result(thrsh)
    !
    ! Returns the low-mass threshold stored in some specific chemical rules
    !
    implicit none
    type(Tchem_rules), intent(in) :: chemRules
    real, dimension(:), pointer :: thrsh
    
    if (associated(chemrules%low_mass_trsh)) then
       thrsh => chemrules%low_mass_trsh
    else
       call msg_warning("Low mass threshold is not set, returning null!", "fu_low_mass_thresholds")
       thrsh => null()
    endif

  end function fu_low_mass_thresholds

  !=====================================================================================

  function fu_mass_lagrangian_particle(chemRules) result(mass)
    !
    ! Returns the low-mass threshold stored in some specific chemical rules
    !
    implicit none
    type(Tchem_rules), intent(in) :: chemRules
    real, dimension(:), pointer :: mass

    mass => chemrules%mass_lagr_particle

  end function fu_mass_lagrangian_particle


  !=====================================================================================

  function fu_aerosol_rules(chemRules) result(rulesAerosol)
    ! Encapsulates the optical-density computation rules
    implicit none
    type(Taerosol_rules), pointer :: rulesAerosol
    type(Tchem_rules), intent(in), target :: chemRules
    rulesAerosol => chemRules%rulesAerosol
  end function fu_aerosol_rules


  !======================================================================================  

  function fu_deposition_rules(chemrules) result(deprules)
    implicit none
    type(Tchem_rules), intent(in) :: chemrules
    
    type(Tdeposition_rules), pointer :: deprules

    deprules => chemrules%rulesDeposition
  end function fu_deposition_rules


  !=====================================================================================

  function fu_chemRunSetup(chemrules) result(setup)
    type(Tchem_rules), intent(in) :: chemrules
    type(TchemicalRunSetup), pointer :: setup

    setup => chemrules%chemrunsetup
  end function fu_chemRunSetup


  !=====================================================================================

  function fu_optical_rules(chemrules) result(rules)
    implicit none
    type(Tchem_rules), intent(in) :: chemrules

    type(Toptical_density_rules), pointer :: rules

    rules => chemrules%rulesOpticDens
  end function fu_optical_rules


  !***************************************************************************
  !
  !  PRIVATE-only functions of this module
  !
  !***************************************************************************

  !***************************************************************************

  real function fu_compute_thresh_for_release(total_amt_src, &
                                            & nEmittingDispGridCells, &
                                            & residence_time_adv, computed_period, timestep, &
                                            & nx, ny, nz, &
                                            & dx_dy, dz, &
                                            & iComputationAccuracy) result(massLowThreshold)
    implicit none
    real, intent(in) :: total_amt_src, dx_dy, dz
    integer, intent(in) :: nx, ny, nz, nEmittingDispGridCells, iComputationAccuracy
    type(silja_interval), intent(in) :: computed_period, residence_time_adv, timestep
!    type(Tsilam_namelist), pointer :: nlChemSetup
        
    ! Local parameters
    real, parameter :: fNonUniformity = 2.0e-5

    ! Local variables
    type(silja_interval) :: lifetime
    real :: fMassUniform, fEmisMassQuantum
    integer :: iType

!    !
!    ! A bit of checking and distributing the tasks to species-specific rules
!    !
!    if(.not. associated(nlChemSetup))then
!      call set_error('Not associated chemistry namelist','fu_compute_thresh_for_release')
!      return
!    endif
    !
    ! iComputationAccuracy varies from 0 to 10, neutral 5. Then, let's make the threshold
    ! accuracy varying roughly +- 2 orders of magnitude
    !
    call msg('Applying standard threshold with accuracy factor:', 3**real(5-iComputationAccuracy))
    !
    ! Get the lifetime due to chemistry; for dynamically-computed emissions
    ! we use the "typical" concentrations rather then the total amnt from the emission
    ! source
    !
    if (residence_time_adv > computed_period) then
            lifetime = computed_period
    else
            lifetime = residence_time_adv
    endif
    !
    ! Mean mass in a grid cell (uniform distribution). That concludes the step 1. Note extremely 
    ! crude assumptions: uniform grid and uniform mass distribution along the vertical.
    ! The second limitation is the mean mass amount emitted per tmie step per cell, for which 
    ! the emission into 2 layers is assumed
    !
    fMassUniform = total_amt_src * (lifetime/computed_period) / (nx*ny*nz*dz*dx_dy)
    fEmisMassQuantum = total_amt_src * (timestep/computed_period) / (nEmittingDispGridCells*2)
    !
    ! The mass threshold is the min of these two
    !
    massLowThreshold = min(fEmisMassQuantum, fMassUniform) * fNonUniformity * &
                     & 3**real(5-iComputationAccuracy)

  end function fu_compute_thresh_for_release


  !*****************************************************************************************

  real function fu_lagr_part_mass_for_release(total_amt_src, &
                                       & nEmittingDispGridCells, &
                                       & residence_time_adv, computed_period, timestep, &
                                       & nLPs) result(lpMass)
    implicit none
    
    real, intent(in) :: total_amt_src
    integer, intent(in) :: nEmittingDispGridCells, nLPs
    type(silja_interval), intent(in) :: computed_period, residence_time_adv, timestep

    ! Local variables
    type(silja_interval) :: lifetime
    real :: fMassUniform, fEmisMassQuantum
    integer :: iType

!    !
!    ! A bit of checking and distributing the tasks to species-specific rules
!    !
!    if(.not. associated(nlChemSetup))then
!      call set_error('Not associated chemistry namelist','fu_compute_thresh_for_release')
!      return
!    endif
    !
    ! iComputationAccuracy varies from 0 to 10, neutral 5. Then, let's make the threshold
    ! accuracy varying roughly +- 2 orders of magnitude
    !
    call msg('Applying standard threshold for this number of LPs:', nLPs)
    !
    ! Get the lifetime due to chemistry; for dynamically-computed emissions
    ! we use the "typical" concentrations rather then the total amnt from the emission
    ! source
    !
!    lifetime = residence_time_adv
    !
    ! Mean mass in a grid cell (uniform distribution). That concludes the step 1. Note extremely 
    ! crude assumptions: uniform grid and uniform mass distribution along the vertical.
    ! The second limitation is the mean mass amount emitted per tmie step per cell, for which 
    ! the emission into 2 layers is assumed
    !
!    fEmisMassQuantum = total_amt_src * (timestep/computed_period) / nEmittingDispGridCells
    !
    ! The mass threshold is the min of these two
    !
!    lpMass = fEmisMassQuantum / nLPs * (residence_time_adv/computed_period)

    lpMass = 1.01 * total_amt_src / nLPs * min(1., (residence_time_adv/computed_period))

  end function fu_lagr_part_mass_for_release

  !************************************************************************************
  !
  ! GPU column chemistry glue (silam-gpu adv/chemcol.mojo, lib_hadv.mojo ccol_*)
  !
  !************************************************************************************

  subroutine ccol_setup(mapTransport, mapShortLived, chemRules, meteo_input, itransf_cbm, fixed_albedo, &
                      & nPhotoArr, n_soot, ind_soot, frac_soot, density, diam)
    ! Decides whether transform_maps runs on the GPU (ccol_state) and creates the device state.
    implicit none
    type(Tmass_map), intent(in) :: mapTransport, mapShortLived
    type(Tchem_rules), intent(in) :: chemRules
    type(Tmeteo_input), intent(in) :: meteo_input
    integer, intent(in) :: itransf_cbm, nPhotoArr, n_soot
    real, intent(in) :: fixed_albedo
    integer, dimension(:), intent(in) :: ind_soot
    real, dimension(:), intent(in) :: frac_soot, density, diam

    character(len=*), parameter :: sub_name = 'ccol_setup'
    integer, parameter :: NIPB = 150, NFP = 40
    character(len=16) :: chEnv
    character(len=200) :: chWhy
    integer :: mode, nsp, nz, nmet, nsl, nvar, nph, i, k, nft, nip, nss, nacid, smode, o, ncol
    integer(c_int32_t), dimension(:), allocatable, target :: ip
    real(c_float), dimension(NFP), target :: fp
    real(c_float), dimension(:), allocatable, target :: ft
    real, dimension(:), allocatable :: lut, atmp, atmo3, sza, o3, alb, ext, scat, tab, eq, rhl, ssltD, spf, den
    integer, dimension(:), allocatable :: slots, isslt
    integer, dimension(6) :: dims, iid
    integer, dimension(5) :: regs
    integer, dimension(3) :: icb
    integer, dimension(17) :: iis
    integer, dimension(20) :: itr
    real, dimension(7) :: ffs
    real, dimension(5) :: csat, dH
    real :: m2m, conv, wind, capes
    logical :: ifOk, ifRh, ifDmat, ifSimple, ifVBS, ifScav
    integer :: nRh, iO3type
    real(c_float), pointer :: pc(:,:), pf(:,:), pm(:,:), pp(:,:), ph(:), pv(:)
    real(c_double), pointer :: pg(:)
    type(c_ptr) :: hs, cbh
    integer(c_int64_t) :: r

    ccol_state = -1
    call get_environment_variable('SILAM_GPU_CHEMCOL', chEnv)
    select case (trim(chEnv))
      case ('1', 'run')
        mode = 1
      case ('check')
        mode = 2
      case default
        return
    end select
    hs = fu_cb5_transport_handle()
    cbh = fu_cb5_gpu_handle()
    chWhy = ''
    if (.not. (c_associated(hs) .and. c_associated(cbh))) chWhy = 'no shared GPU transport + CB5 solver'

    if (len_trim(chWhy) == 0) then
      call cb5_gpu_pinned(pc, pf, pm, pp, ph, pv, pg)
      if (.not. (associated(pc) .and. associated(pp))) chWhy = 'GPU CB5 solver arrays missing'
    endif
    if (len_trim(chWhy) > 0) then
      call msg_warning('GPU column chemistry not possible (' // trim(chWhy) // '): CPU passes used', sub_name)
      return
    endif
    nsp = mapTransport%nSpecies
    nz = mapTransport%n3d
    ncol = mapTransport%nx * mapTransport%ny
    nmet = meteo_input%nQuantities
    nsl = mapShortLived%nSpecies
    nvar = size(pc, 2)
    nph = size(pp, 2)
    if (nz > 32 .or. nsp > 128 .or. nsl > 8 .or. nph > 32) chWhy = 'too many levels / species / photo slots'
    if (mapTransport%nSrc /= 1) chWhy = 'several sources'
    if (nsl > 0) then
      if (mapShortLived%nSrc /= 1) chWhy = 'several sources in the short-lived map'
    endif
    if (chemRules%ifOnesAdjust) chWhy = 'ones adjustment'
    if (.not. chemRules%need_photo_lut) chWhy = 'no photolysis LUT'
    if (chemRules%cloud_model_for_photolysis /= detailed_cloud) chWhy = 'photolysis cloud model is not DETAILED'
    select case (chemRules%PhotoO3col)
      case (standard_atmosphere)
        iO3type = 0
      case (meteo_column)
        iO3type = 1
      case default
        iO3type = -1
        chWhy = 'photolysis O3 column from the mass map'
    end select
    !
    ! Transformations: DMAT (before CB5) and CB5; aerosol dynamics SIMPLE (before VBS) and VBS
    !
    ifDmat = .false.
    ifSimple = .false.
    ifVBS = .false.
    do i = 1, chemRules%nTransformations
      if (.not. fu_if_eulerian_present(chemRules%iWhomToApplyTransform(i))) cycle
      select case (chemRules%iTransformTypes(i))
        case (transformation_sulphur_dmat)
          if (i > itransf_cbm) chWhy = 'DMAT after CB5'
          ifDmat = .true.
        case (transformation_cbm5_SOA, int_missing)
        case default
          chWhy = 'transformation ' // trim(fu_str(chemRules%iTransformTypes(i)))
      end select
    end do
    do i = 1, chemRules%nAerosolDynamics
      if (.not. fu_if_eulerian_present(chemRules%iWhomToApplyAerDyn(i))) cycle
      select case (chemRules%iAerosolDynTypes(i))
        case (aerosol_dynamics_simple)
          if (ifVBS) chWhy = 'SIMPLE after VBS'
          ifSimple = .true.
        case (aerosol_dynamics_VBS)
          ifVBS = .true.
        case (int_missing)
        case default
          chWhy = 'aerosol dynamics ' // trim(fu_str(chemRules%iAerosolDynTypes(i)))
      end select
    end do
    ifScav = chemRules%rulesDeposition%scavengingType /= scavNoScav
    if (len_trim(chWhy) > 0) then
      call msg_warning('GPU column chemistry not possible (' // trim(chWhy) // '): CPU passes used', sub_name)
      return
    endif

    allocate(ip(0:NIPB + n_soot + 64 + 64 - 1))
    ip = -1
    fp = 0.
    nft = 0
    allocate(ft(1024))
    !
    ! Sizes and meteo rows
    !
    ip(0:4) = (/nsp, nz, nmet, nvar, nsl/)
    ip(5) = qpos(temperature_flag)
    ip(6) = qpos(relative_humidity_flag)
    ip(7) = qpos(height_flag)
    ip(8) = qpos(total_cloud_cover_flag)
    ip(9) = qpos(abl_height_m_flag)
    ip(10) = qpos(pressure_flag)
    ip(11) = qpos(specific_humidity_flag)
    ip(12) = qpos(cell_size_x_flag)
    ip(13) = qpos(cell_size_y_flag)
    ip(14) = qpos(latitude_flag)
    ip(15) = qpos(cwcabove_3d_flag)
    ip(16) = qpos(cloud_ice_flag)
    ip(17) = qpos(cloud_cover_flag)
    ip(18) = qpos(cell_size_z_flag)
    ip(19) = qpos(air_density_flag)
    ip(20) = qpos(disp_cell_airmass_flag)
    ip(21) = qpos(cloud_water_flag)
    ip(22) = qpos(meteo_total_O3column_flag)
    ip(23) = qpos(albedo_flag)
    ip(24) = qpos(total_precipitation_int_flag)
    ip(25) = qpos(pwcabove_3d_flag)
    ip(26) = qpos(u_flag)
    ip(27) = qpos(v_flag)
    ip(28) = qpos(cape_flag)
    ip(29) = qpos(fraction_of_land_flag)
    ! always needed: temperature, RH, total cloud, pressure, humidity, cell x/y, latitude, cloud ice,
    ! cloud cover, air density and mass, cloud water
    do k = 5, 21
      if (any(k == (/5,6,8,10,11,12,13,14,16,17,19,20,21/)) .and. ip(k) < 0) chWhy = 'meteo row ' // trim(fu_str(k))
    end do
    if (ifDmat .and. (ip(7) < 0 .or. ip(9) < 0)) chWhy = 'height / ABL height for DMAT'
    if (iO3type == 1 .and. ip(22) < 0) chWhy = 'meteo O3 column'
    if (fixed_albedo == real_missing .and. ip(23) < 0) chWhy = 'albedo'
    !
    ! Photolysis
    !
    allocate(slots(nph))
    call cb5_gpu_col_params(nPhotoArr, slots, icb, m2m)
    call photo_gpu_tables(slots, dims, regs, lut, atmp, atmo3, sza, o3, alb)
    ip(30) = nph
    ip(31:36) = dims(1:6)
    ip(37:41) = regs(1:5) - 1
    ip(42) = iO3type
    ip(43) = merge(1, 0, chemRules%ifPhotoAOD)
    do i = 1, nph
      if (slots(i) == pd_no2) ip(96) = i - 1
      if (slots(i) == pd_open) ip(97) = i - 1
    end do
    if (ip(97) >= 0 .and. ip(96) < 0) chWhy = 'NO2 photolysis slot'
    call addt(lut, ip(110))
    call addt(atmp, ip(111))
    call addt(atmo3, ip(112))
    call addt(sza, ip(113))
    call addt(o3, ip(114))
    call addt(alb, ip(115))
    if (chemRules%ifPhotoAOD) then
      call photoatt_gpu_tables(nsp, ext, scat, nRh, ifRh, ifOk)
      if (.not. (ifOk .and. ifRh .and. ip(6) >= 0)) chWhy = 'photolysis AOD tables'
      ip(44) = nRh
      call addt(ext, ip(116))
      call addt(scat, ip(117))
    endif
    ! detailed cloud: soot and aerosol number
    ip(45) = n_soot
    call addt(frac_soot(1:max(n_soot,1)), ip(118))
    allocate(den(nsp))
    do i = 1, nsp
      if (diam(i) > 0) then
        den(i) = density(i)*1.33*3.14*(0.5*diam(i))**3
      else
        den(i) = 0.
      endif
    end do
    call addt(den, ip(119))
    o = NIPB
    ip(140) = o
    do i = 1, n_soot
      ip(o) = ind_soot(i) - 1
      o = o + 1
    end do
    ip(98) = merge(0, 1, fixed_albedo == real_missing)
    fp(6) = merge(0., fixed_albedo, fixed_albedo == real_missing)
    !
    ! DMAT
    !
    ip(99) = merge(1, 0, ifDmat)
    if (ifDmat) then
      call dmat_gpu_params(chemRules%rulesSulphurDMAT, ifOk, iid, tab, conv)
      if (.not. ifOk) chWhy = 'DMAT options (only mass-map OH, simple solubility)'
      ip(46:49) = z0(iid(1:4))
      ip(50:51) = iid(5:6)
      call addt(tab, ip(120))
      fp(7) = conv
    endif
    !
    ! CB5
    !
    ip(52) = icb(2) - 1     ! XO2
    ip(53) = icb(1) - 1     ! NO
    ip(54) = icb(3) - 1     ! HO2
    fp(1) = m2m
    !
    ! SIMPLE
    !
    ip(55:69) = 0
    nss = 0
    if (ifSimple) then
      call ads_gpu_params(chemRules%rulesAerDynSimple, ifOk, iis, ffs, eq, rhl, ssltD, isslt)
      if (.not. ifOk) chWhy = 'SIMPLE options (OH aging, tau > 0, sea salt parameters)'
      ip(55) = iis(1)
      ip(56:59) = z0(iis(2:5))
      ip(60) = iis(6)
      ip(61:63) = z0(iis(7:9))
      ip(64) = iis(10)
      ip(65:66) = z0(iis(11:12))
      ip(67) = iis(13)
      ip(68) = z0s(iis(14))
      nss = iis(15)
      ip(69) = nss
      ip(100:101) = iis(16:17)
      fp(9:15) = ffs(1:7)       ! stick, alpha, beta, DRH, density, M(HNO3), eq Tmin
      call addt(eq, ip(122))
      call addt(rhl, ip(123))
      call addt(ssltD, ip(121))
      ip(141) = o
      do i = 1, nss
        ip(o) = isslt(i) - 1
        o = o + 1
      end do
    endif
    !
    ! VBS
    !
    ip(70) = merge(1, 0, ifVBS)
    if (ifVBS) then
      call vbs_gpu_params(chemRules%rulesAerDynVBS, itr, csat, dH)
      ip(71:90) = z0(itr)
      fp(21:25) = csat
      fp(26:30) = dH
    endif
    !
    ! Mass check thresholds
    !
    call addt(chemRules%low_cnc_trsh(1:nsp), ip(124))
    call addt(chemRules%low_mass_trsh(1:nsp), ip(125))
    !
    ! Scavenging
    !
    ip(95) = merge(1, 0, ifScav)
    nacid = 0
    if (ifScav) then
      call scav_gpu_params(chemRules%rulesDeposition, mapTransport%species, nsp, ifOk, smode, wind, capes, spf)
      if (.not. ifOk) chWhy = 'scavenging type / max rate dependence (only 2018)'
      if (any(ip((/8, 10, 15, 18, 24, 25/)) < 0)) chWhy = 'meteo for scavenging'
      if ((smode == 0 .or. smode == 2) .and. any(ip(26:27) < 0)) chWhy = 'wind for scavenging'
      if ((smode == 1 .or. smode == 2) .and. any(ip((/9, 28/)) < 0)) chWhy = 'CAPE / ABL for scavenging'
      if (smode == 2 .and. ip(29) < 0) chWhy = 'land fraction for scavenging'
      ip(94) = smode
      fp(16) = wind
      fp(17) = capes
      call addt(spf, ip(126))
      ip(91) = z0s(indSO2)
      ip(92) = z0s(indNH3)
      nacid = nStrongAcidSpecies
      if (nacid > 64) chWhy = 'too many strong acids'
      ip(93) = nacid
      ip(142) = o
      do i = 1, min(nacid, 64)
        ip(o) = indStrongAcidSpecies(i) - 1
        o = o + 1
      end do
    endif
    nip = o
    !
    ! Constants
    !
    fp(2) = std_pressure_sl
    fp(3) = gas_constant_uni
    fp(4) = molecular_weight_air
    fp(5) = molecular_weight_water
    fp(8) = pi
    fp(18) = gas_constant_dryair
    fp(19) = freezing_point_of_water
    fp(20) = boltzmann_const
    fp(31) = zero_celcius

    if (len_trim(chWhy) > 0) then
      call msg_warning('GPU column chemistry not possible (' // trim(chWhy) // '): CPU passes used', sub_name)
      return
    endif

    r = c_ccol_create(hs, cbh, int(ncol, c_int64_t), int(nz, c_int32_t), int(nsp, c_int32_t), &
                    & int(nmet, c_int32_t), int(nsl, c_int32_t), int(nip, c_int32_t), c_loc(ip(0)), &
                    & int(NFP, c_int32_t), c_loc(fp(1)), int(nft, c_int64_t), c_loc(ft(1)))
    if (r == 0) then
      call msg_warning('ccol_create failed: CPU passes used', sub_name)
      return
    endif
    ccol_cs = transfer(r, ccol_cs)
    ccol_nsp = nsp
    ccol_nz = nz
    ccol_ncol = ncol
    ccol_nmet = nmet
    ccol_nsl = nsl
    ccol_nvar = nvar
    ccol_nph = nph
    ccol_m2m = m2m
    call c_f_pointer(c_ccol_host_ptr(ccol_cs, 0_c_int32_t), ccol_met, (/nmet, nz, ncol/))
    call c_f_pointer(c_ccol_host_ptr(ccol_cs, 1_c_int32_t), ccol_colf, (/3, ncol/))
    call c_f_pointer(c_ccol_host_ptr(ccol_cs, 2_c_int32_t), ccol_vol, (/nz, ncol/))
    call c_f_pointer(c_ccol_host_ptr(ccol_cs, 3_c_int32_t), ccol_cv, (/ncol/))
    call c_f_pointer(c_ccol_host_ptr(ccol_cs, 4_c_int32_t), ccol_att, (/4, ncol/))
    call c_f_pointer(c_ccol_host_ptr(ccol_cs, 5_c_int32_t), ccol_wd, (/nsp, ncol/))
    call c_f_pointer(c_ccol_host_ptr(ccol_cs, 6_c_int32_t), ccol_gsum, (/2*nsp/))
    call c_f_pointer(c_ccol_host_ptr(ccol_cs, 7_c_int32_t), ccol_err, (/8/))
    call c_f_pointer(c_ccol_host_ptr(ccol_cs, 8_c_int32_t), ccol_hst, (/nz, ncol/))
    ccol_state = mode
    ccol_dev_init = .false.
    call msg('GPU column chemistry ' // trim(chEnv) // ': nip, nft', nip, nft)
    do i = 1, meteo_input%nQuantities
      call msg('GPU column chemistry meteo input ' // trim(fu_quantity_short_string(meteo_input%quantity(i))) // &
             & ' (type, buffer index, multi-level):', (/meteo_input%q_type(i), meteo_input%idx(i), &
             & merge(1, 0, fu_multi_level_quantity(meteo_input%quantity(i)))/))
    end do

  contains

    integer function qpos(flag)
      integer, intent(in) :: flag
      integer :: j
      qpos = -1
      do j = 1, meteo_input%nQuantities
        if (meteo_input%quantity(j) == flag) then
          if (qpos >= 0) then
            call msg_warning('Meteo quantity twice in the input, the first used: ' // &
                           & trim(fu_quantity_short_string(flag)), sub_name)
          else
            qpos = j - 1
          endif
        endif
      end do
    end function qpos

    elemental integer function z0(i)
      integer, intent(in) :: i
      if (i > 0) then
        z0 = i - 1
      else
        z0 = -1
      endif
    end function z0

    integer function z0s(i)
      integer, intent(in) :: i
      z0s = z0(i)
    end function z0s

    subroutine addt(x, off)
      real, dimension(:), intent(in) :: x
      integer(c_int32_t), intent(out) :: off
      real(c_float), dimension(:), allocatable :: t
      if (nft + size(x) > size(ft)) then
        allocate(t(max(2*size(ft), nft + size(x))))
        t(1:nft) = ft(1:nft)
        call move_alloc(t, ft)
      endif
      off = nft
      ft(nft+1:nft+size(x)) = x
      nft = nft + size(x)
    end subroutine addt

  end subroutine ccol_setup


  !************************************************************************************

  subroutine ccol_pack(mapTransport, meteo_input, met_buf, disp_buf, pHorizInterpStruct, pVertInterpStruct, &
                     & ifHorizInterp, ifVertInterp, ind_dz, now, metMode)
    ! Meteo columns, column values and cell volumes of this step into the pinned arrays.
    ! metMode 1: of the meteo, only the quantities computed on the host for the GPU meteo columns (cmet_v2)
    implicit none
    type(Tmass_map), intent(in) :: mapTransport
    type(Tmeteo_input), intent(in) :: meteo_input
    type(Tfield_buffer), pointer :: met_buf, disp_buf
    type(THorizInterpStruct), intent(in) :: pHorizInterpStruct
    type(TVertInterpStruct), intent(in) :: pVertInterpStruct
    logical, intent(in) :: ifHorizInterp, ifVertInterp
    integer, intent(in) :: ind_dz
    type(silja_time), intent(in) :: now
    integer, intent(in) :: metMode
    integer :: ix, iy, i1d, i3d, nx, j, iQ, ncol
    real :: lat, lon, dz
    real, dimension(:), pointer :: cell_size_x, cell_size_y, dz_past, dz_future

    cell_size_x => fu_grid_data(dispersion_cell_x_size_fld)
    cell_size_y => fu_grid_data(dispersion_cell_y_size_fld)
    nx = mapTransport%nx
    ncol = nx * mapTransport%ny
    !$OMP PARALLEL DO collapse(2) schedule(guided) DEFAULT(SHARED) PRIVATE(ix, iy, i1d, i3d, lat, lon, dz, &
    !$OMP & dz_past, dz_future, j, iQ)
    do iy = 1, mapTransport%ny
      do ix = 1, nx
        if (error) cycle
        i1d = (iy-1)*nx + ix
        if (metMode == 0) then
          call fill_in_meteo_input_column(meteo_input, ccol_met(:,:,i1d), met_buf, disp_buf, &
                                        & ix, iy, mapTransport%n3d, pHorizInterpStruct, pVertInterpStruct, &
                                        & ifHorizInterp, ifVertInterp)
        else
          do j = 1, cmet_n2      ! as fill_in_meteo_input_column for the lowest level (copied upwards)
            iQ = cmet_iq(cmet_n3 + cmet_nd + j)
            if (meteo_input%q_type(iQ) == meteo_dynamic_flag .or. &
              & meteo_input%q_type(iQ) == meteo_single_time_flag) then
              cmet_v2((j-1)*ncol + i1d) = fu_get_value(met_buf, meteo_input%idx(iQ), nx_meteo, ix, iy, 1, &
                                                     & pHorizInterpStruct, pVertInterpStruct, &
                                                     & ifHorizInterp, ifVertInterp)
            else
              cmet_v2((j-1)*ncol + i1d) = fu_get_value(disp_buf, meteo_input%idx(iQ), nx_dispersion, ix, iy, 1, &
                                                     & pHorizInterpStruct, pVertInterpStruct, .false., .false.)
            endif
          end do
        endif
        lat = fu_lat_geographical_from_grid(real(ix), real(iy), dispersion_grid)
        lon = fu_lon_geographical_from_grid(real(ix), real(iy), dispersion_grid)
        ccol_colf(1, i1d) = lat
        ccol_colf(2, i1d) = fu_solar_zenith_angle_cos(lon, lat, now)
        ccol_colf(3, i1d) = cell_size_x(i1d)*cell_size_y(i1d)
        do i3d = 1, mapTransport%n3d
          dz_past => disp_buf%p4d(ind_dz)%past%p2d(i3d)%ptr
          dz_future => disp_buf%p4d(ind_dz)%future%p2d(i3d)%ptr
          dz = met_buf%weight_past*dz_past(i1d) + (1.0-met_buf%weight_past)*dz_future(i1d)
          ccol_vol(i3d, i1d) = dz * cell_size_x(i1d) * cell_size_y(i1d)
        end do
        ccol_cv(i1d) = merge(1_c_int32_t, 0_c_int32_t, mapTransport%ifColumnValid(1,ix,iy))
      end do
    end do
    !$OMP END PARALLEL DO
  end subroutine ccol_pack


  !************************************************************************************

  subroutine ccol_begin(mapTransport, mapShortLived, mapWetDep, garbage, &
                      & met_buf, disp_buf, meteo_input, aer_att_surf, cld_att_surf, aer_att_0, cld_att_0, &
                      & pHorizInterpStruct, pVertInterpStruct, ifHorizInterp, ifVertInterp, ind_dz, &
                      & chemRules, seconds, now)
    ! Run mode: the whole transform_maps on the GPU. Check mode: GPU pass 1 and its results kept.
    implicit none
    type(Tmass_map), intent(inout), target :: mapTransport, mapShortLived, mapWetDep
    real, dimension(:,:), intent(inout) :: garbage
    type(Tfield_buffer), pointer :: met_buf, disp_buf
    type(Tmeteo_input), intent(in) :: meteo_input
    real, dimension(:,:), intent(inout), target :: aer_att_surf, cld_att_surf, aer_att_0, cld_att_0
    type(THorizInterpStruct), intent(in) :: pHorizInterpStruct
    type(TVertInterpStruct), intent(in) :: pVertInterpStruct
    logical, intent(in) :: ifHorizInterp, ifVertInterp
    integer, intent(in) :: ind_dz
    type(Tchem_rules), intent(in) :: chemRules
    real, intent(in) :: seconds
    type(silja_time), intent(in) :: now
    character(len=*), parameter :: sub_name = 'ccol_begin'
    type(c_ptr) :: hs, cbh
    integer(c_int32_t) :: ires, imode
    integer :: nc, ncol, nx, ny, ix, iy, i1d, nsp
    real(c_float), dimension(:), allocatable, target :: tmp
    character(len=32) :: chEnv

    hs = fu_cb5_transport_handle()
    cbh = fu_cb5_gpu_handle()
    nsp = ccol_nsp
    ncol = ccol_ncol
    nc = ccol_nz * ncol
    nx = mapTransport%nx
    ny = mapTransport%ny

    call start_count('ccol_pack')
    if (cmet_mode < 0) then
      call get_environment_variable('SILAM_GPU_CMET', chEnv)
      cmet_mode = 1                                   ! default: GPU (bit-identical to the CPU columns)
      if (trim(chEnv) == '0') cmet_mode = 0
      if (trim(chEnv) == 'check') cmet_mode = 2
      if (cmet_mode > 0) call cmet_gpu_setup(meteo_input, met_buf, disp_buf, pHorizInterpStruct, &
                                           & pVertInterpStruct, ifHorizInterp, ifVertInterp, nx, ny)
      if (error) return
    endif
    if (cmet_mode > 0) then
      call cmet_gpu_refresh(meteo_input, met_buf, disp_buf, pHorizInterpStruct, pVertInterpStruct, &
                          & ifHorizInterp, ifVertInterp, nx, ny)
      if (error) return
    endif
    if (cmet_mode /= 1) call ccol_pack(mapTransport, meteo_input, met_buf, disp_buf, pHorizInterpStruct, &
                                     & pVertInterpStruct, ifHorizInterp, ifVertInterp, ind_dz, now, 0)
    if (cmet_mode > 0) call ccol_pack(mapTransport, meteo_input, met_buf, disp_buf, pHorizInterpStruct, &
                                    & pVertInterpStruct, ifHorizInterp, ifVertInterp, ind_dz, now, 1)
    if (error) return
    ires = c_ccol_put(hs, ccol_cs, merge(4_c_int32_t, 0_c_int32_t, cmet_mode == 1))
    if (cmet_mode > 0) then
      ires = ires + c_cmet_put(hs, ccol_cs, 3_c_int32_t, c_loc(cmet_v2)) + &
           & c_cmet_run(hs, ccol_cs, real(met_buf%weight_past, c_float), real(disp_buf%weight_past, c_float))
      if (cmet_mode == 2) call cmet_gpu_compare(meteo_input, hs)
    endif
    call stop_count('ccol_pack')
    if (ccol_state == 2 .or. .not. ccol_dev_init) then   ! h_start and the attenuations from the host
      ccol_hst(1:ccol_nz, 1:ncol) = reshape(cb4_h_start_array, (/ccol_nz, ncol/))
      ccol_att(1, :) = reshape(aer_att_surf(1:nx,1:ny), (/ncol/))
      ccol_att(2, :) = reshape(cld_att_surf(1:nx,1:ny), (/ncol/))
      ccol_att(3, :) = reshape(cld_att_0(1:nx,1:ny), (/ncol/))     ! get_photorates_column gets them swapped
      ccol_att(4, :) = reshape(aer_att_0(1:nx,1:ny), (/ncol/))
      ires = ires + c_ccol_put(hs, ccol_cs, 1_c_int32_t) + c_ccol_put(hs, ccol_cs, 2_c_int32_t)
      ccol_dev_init = .true.
    endif
    if (.not. gpu_maps_dev) ires = ires + c_ccol_map(hs, c_loc(mapTransport%arM(1,1,1,1,1)), 1_c_int32_t)
    if (ires /= 0) then
      call set_error('GPU column chemistry: upload failed', sub_name)
      return
    endif
    imode = merge(0_c_int32_t, 1_c_int32_t, ccol_state == 1)
    ires = c_ccol_run(hs, ccol_cs, cbh, imode, real(seconds, c_float), &
                    & real(fu_cb5_ch4_base(chemRules%rulesCBM5_SOA, now), c_float), &
                    & real(fu_photo_toa_scaling(now), c_float), int(fu_photo_season0(now), c_int32_t))
    if (ires /= 0) then
      call set_error('GPU column chemistry: ccol_run failed', sub_name)
      return
    endif

    if (ccol_state == 1) then
      !
      ! Results: masses, attenuations, wet deposition, garbage, error counters
      !
      ires = 0
      if (.not. gpu_maps_dev) ires = c_ccol_map(hs, c_loc(mapTransport%arM(1,1,1,1,1)), 0_c_int32_t)
      if (ccol_nsl > 0) ires = ires + c_ccol_sl(hs, ccol_cs, c_loc(mapShortLived%arM(1,1,1,1,1)), 0_c_int32_t)
      if (ires /= 0) then
        call set_error('GPU column chemistry: download failed', sub_name)
        return
      endif
      call ccol_apply(mapWetDep, garbage, aer_att_surf, cld_att_surf, aer_att_0, cld_att_0, nx, ny)
    else
      !
      ! Check mode: keep the GPU pass 1 (the host maps stay untouched for the CPU passes)
      !
      if (.not. allocated(ccg_conc)) then
        allocate(ccg_conc(nc, ccol_nvar), ccg_fix(nc, 5), ccg_met(nc, 5), ccg_photo(nc, ccol_nph), &
               & ccg_hst(nc), ccg_vol(nc), ccg_map(nsp*nc), ccg_sl(max(ccol_nsl,1)*nc), ccg_att(4, ncol), &
               & ccg_wd0(nsp, ncol), ccg_garb0(nsp))
      endif
      allocate(tmp(nc * max(ccol_nvar, ccol_nph, 5)))
      ires = c_ccol_get_dev(hs, ccol_cs, cbh, 0_c_int32_t, c_loc(tmp(1)))
      ccg_conc = reshape(tmp(1:nc*ccol_nvar), (/nc, ccol_nvar/))
      ires = ires + c_ccol_get_dev(hs, ccol_cs, cbh, 1_c_int32_t, c_loc(tmp(1)))
      ccg_fix = reshape(tmp(1:nc*5), (/nc, 5/))
      ires = ires + c_ccol_get_dev(hs, ccol_cs, cbh, 2_c_int32_t, c_loc(tmp(1)))
      ccg_met = reshape(tmp(1:nc*5), (/nc, 5/))
      ires = ires + c_ccol_get_dev(hs, ccol_cs, cbh, 3_c_int32_t, c_loc(tmp(1)))
      ccg_photo = reshape(tmp(1:nc*ccol_nph), (/nc, ccol_nph/))
      ires = ires + c_ccol_get_dev(hs, ccol_cs, cbh, 4_c_int32_t, c_loc(tmp(1)))
      ccg_hst = tmp(1:nc)
      ires = ires + c_ccol_get_dev(hs, ccol_cs, cbh, 5_c_int32_t, c_loc(tmp(1)))
      ccg_vol = tmp(1:nc)
      deallocate(tmp)
      allocate(tmp(nsp*nc))
      ires = ires + c_ccol_get_dev(hs, ccol_cs, cbh, 6_c_int32_t, c_loc(tmp(1)))
      ccg_map = tmp
      deallocate(tmp)
      if (ccol_nsl > 0) then
        allocate(tmp(ccol_nsl*nc))
        ires = ires + c_ccol_sl(hs, ccol_cs, c_loc(tmp(1)), 0_c_int32_t)
        ccg_sl(1:ccol_nsl*nc) = tmp
        deallocate(tmp)
      endif
      ccg_att(:,:) = ccol_att(:,:)
      if (ires /= 0) call set_error('GPU column chemistry: check copies failed', sub_name)
      call ccol_errors(.false.)
    endif
  end subroutine ccol_begin


  !************************************************************************************

  subroutine ccol_apply(mapWetDep, garbage, aer_att_surf, cld_att_surf, aer_att_0, cld_att_0, nx, ny)
    implicit none
    type(Tmass_map), intent(inout) :: mapWetDep
    real, dimension(:,:), intent(inout) :: garbage
    real, dimension(:,:), intent(inout) :: aer_att_surf, cld_att_surf, aer_att_0, cld_att_0
    integer, intent(in) :: nx, ny
    integer :: ix, iy, i1d, nsp
    nsp = ccol_nsp
    !$OMP PARALLEL DO collapse(2) DEFAULT(SHARED) PRIVATE(ix, iy, i1d)
    do iy = 1, ny
      do ix = 1, nx
        i1d = (iy-1)*nx + ix
        aer_att_surf(ix,iy) = ccol_att(1,i1d)
        cld_att_surf(ix,iy) = ccol_att(2,i1d)
        cld_att_0(ix,iy) = ccol_att(3,i1d)
        aer_att_0(ix,iy) = ccol_att(4,i1d)
        mapWetDep%arM(1:nsp,1,1,ix,iy) = mapWetDep%arM(1:nsp,1,1,ix,iy) + ccol_wd(1:nsp,i1d)
      end do
    end do
    !$OMP END PARALLEL DO
    garbage(1,1:ccol_nvar) = garbage(1,1:ccol_nvar) + real(ccol_gsum(1:ccol_nvar) / ccol_m2m)
    garbage(1,1:nsp) = garbage(1,1:nsp) + real(ccol_gsum(nsp+1:2*nsp))
    call ccol_errors(.true.)
  end subroutine ccol_apply


  !************************************************************************************

  subroutine ccol_errors(ifPass2)
    ! The error counters of the GPU passes (pass 2 counters only when it ran)
    implicit none
    logical, intent(in) :: ifPass2
    character(len=*), parameter :: sub_name = 'ccol_errors'
    integer :: nErr
    if (ccol_err(7) > 0) call msg('GPU chemistry: cells with negative concentrations after CB5:', &
                                & int(ccol_err(7)))
    nErr = ccol_err(1) + ccol_err(2)
    if (ifPass2) nErr = nErr + ccol_err(3) + ccol_err(4) + ccol_err(5) + ccol_err(6)
    if (nErr > 0) then
      call msg('GPU chemistry errors: LUT rates, DMAT, NH4NO3, negative mass, CB5 solver, scavenging', &
             & int(ccol_err(1:6)))
      call set_error('Trouble in the GPU column chemistry', sub_name)
    endif
  end subroutine ccol_errors


  !************************************************************************************

  subroutine ccol_check1(mapTransport, mapShortLived, aer_att_surf, cld_att_surf, aer_att_0, cld_att_0)
    ! Check mode, after the CPU pass 1: compare with the GPU pass 1
    implicit none
    type(Tmass_map), intent(in) :: mapTransport, mapShortLived
    real, dimension(:,:), intent(in) :: aer_att_surf, cld_att_surf, aer_att_0, cld_att_0
    real(c_float), pointer :: pc(:,:), pf(:,:), pm(:,:), pp(:,:), ph(:), pv(:)
    real(c_double), pointer :: pg(:)
    integer :: nc, ncol, nx, ny
    nc = ccol_nz * ccol_ncol
    ncol = ccol_ncol
    nx = mapTransport%nx
    ny = mapTransport%ny
    call cb5_gpu_pinned(pc, pf, pm, pp, ph, pv, pg)
    call ccol_cmp('p1 conc', ccg_conc, pc(1:nc,1:ccol_nvar), ccol_nvar, nc, .false.)
    call ccol_cmp('p1 fix', ccg_fix, pf(1:nc,1:5), 5, nc, .false.)
    call ccol_cmp('p1 met', ccg_met, pm(1:nc,1:5), 5, nc, .false.)
    call ccol_cmp('p1 photo', ccg_photo, pp(1:nc,1:ccol_nph), ccol_nph, nc, .false.)
    call ccol_cmp('p1 h_start', ccg_hst, ph(1:nc), 1, nc, .false.)
    call ccol_cmp('p1 volume', ccg_vol, pv(1:nc), 1, nc, .false.)
    call ccol_cmp('p1 map', ccg_map, mapTransport%arM(1:ccol_nsp,1:1,1:ccol_nz,1:nx,1:ny), ccol_nsp, nc, .true.)
    if (ccol_nsl > 0) call ccol_cmp('p1 SL map', ccg_sl, &
                                  & mapShortLived%arM(1:ccol_nsl,1:1,1:ccol_nz,1:nx,1:ny), ccol_nsl, nc, .true.)
    call ccol_cmp('aer_att_surf', ccg_att(1,:), aer_att_surf(1:nx,1:ny), 1, ncol, .false.)
    call ccol_cmp('cld_att_surf', ccg_att(2,:), cld_att_surf(1:nx,1:ny), 1, ncol, .false.)
    call ccol_cmp('cld_att_0', ccg_att(3,:), cld_att_0(1:nx,1:ny), 1, ncol, .false.)
    call ccol_cmp('aer_att_0', ccg_att(4,:), aer_att_0(1:nx,1:ny), 1, ncol, .false.)
  end subroutine ccol_check1


  !************************************************************************************

  subroutine ccol_check_run2(mapTransport, mapShortLived, mapWetDep, garbage, seconds)
    ! Check mode, after the solver and before the CPU pass 2: GPU pass 2 from the same state
    implicit none
    type(Tmass_map), intent(inout), target :: mapTransport, mapShortLived, mapWetDep
    real, dimension(:,:), intent(in) :: garbage
    real, intent(in) :: seconds
    type(c_ptr) :: hs, cbh
    integer(c_int32_t) :: ires
    hs = fu_cb5_transport_handle()
    cbh = fu_cb5_gpu_handle()
    ires = c_ccol_map(hs, c_loc(mapTransport%arM(1,1,1,1,1)), 1_c_int32_t)
    if (ccol_nsl > 0) ires = ires + c_ccol_sl(hs, ccol_cs, c_loc(mapShortLived%arM(1,1,1,1,1)), 1_c_int32_t)
    ccg_wd0 = reshape(mapWetDep%arM(1:ccol_nsp,1,1,1:mapTransport%nx,1:mapTransport%ny), (/ccol_nsp, ccol_ncol/))
    ccg_garb0 = garbage(1,1:ccol_nsp)
    ires = ires + c_ccol_run(hs, ccol_cs, cbh, 2_c_int32_t, real(seconds, c_float), 0., 0., 0_c_int32_t)
    if (ires /= 0) call set_error('GPU column chemistry: check pass 2 failed', 'ccol_check_run2')
  end subroutine ccol_check_run2


  !************************************************************************************

  subroutine ccol_check2(mapTransport, mapShortLived, mapWetDep, garbage)
    ! Check mode, after the CPU pass 2
    implicit none
    type(Tmass_map), intent(in) :: mapTransport, mapShortLived, mapWetDep
    real, dimension(:,:), intent(in) :: garbage
    type(c_ptr) :: hs
    integer(c_int32_t) :: ires
    integer :: nc, nx, ny
    real(c_float), dimension(:), allocatable, target :: tmp
    character(len=400) :: chTmp
    hs = fu_cb5_transport_handle()
    nc = ccol_nz * ccol_ncol
    nx = mapTransport%nx
    ny = mapTransport%ny
    allocate(tmp(ccol_nsp*nc))
    ires = c_ccol_map(hs, c_loc(tmp(1)), 0_c_int32_t)
    call ccol_cmp('p2 map', tmp, mapTransport%arM(1:ccol_nsp,1:1,1:ccol_nz,1:nx,1:ny), ccol_nsp, nc, .true.)
    deallocate(tmp)
    if (ccol_nsl > 0) then
      allocate(tmp(ccol_nsl*nc))
      ires = ires + c_ccol_sl(hs, ccol_cs, c_loc(tmp(1)), 0_c_int32_t)
      call ccol_cmp('p2 SL map', tmp, mapShortLived%arM(1:ccol_nsl,1:1,1:ccol_nz,1:nx,1:ny), ccol_nsl, nc, .true.)
      deallocate(tmp)
    endif
    call ccol_cmp('p2 wet dep', ccol_wd, &
                & reshape(mapWetDep%arM(1:ccol_nsp,1,1,1:nx,1:ny), (/ccol_nsp, ccol_ncol/)) - ccg_wd0, &
                & ccol_nsp, ccol_ncol, .true.)
    write(chTmp, '(A,2ES14.6)') 'GPU chemcol check p2 garbage sum: GPU, CPU ', &
                                & sum(ccol_gsum(ccol_nsp+1:2*ccol_nsp)), sum(garbage(1,1:ccol_nsp) - ccg_garb0)
    call msg(chTmp)
    call ccol_errors(.true.)
  end subroutine ccol_check2


  !************************************************************************************

  subroutine ccol_cmp(name, a, b, nk, nc, kfirst)
    ! Prints how far a (GPU) is from b (CPU): per variable k, differences relative to max |b(k,:)|
    implicit none
    character(len=*), intent(in) :: name
    integer, intent(in) :: nk, nc
    real, dimension(*), intent(in) :: a, b
    logical, intent(in) :: kfirst                  ! (nk, nc) if true, else (nc, nk)
    integer :: k, i, j, kw, iw, nbad, nbadel
    real :: mx, d, worst
    character(len=400) :: chTmp
    worst = 0.
    kw = 0
    iw = 0
    nbad = 0
    nbadel = 0
    do k = 1, nk
      mx = 0.
      do i = 1, nc
        if (kfirst) then
          j = k + nk*(i-1)
        else
          j = i + nc*(k-1)
        endif
        mx = max(mx, abs(b(j)))
      end do
      if (mx == 0.) mx = tiny(mx)
      do i = 1, nc
        if (kfirst) then
          j = k + nk*(i-1)
        else
          j = i + nc*(k-1)
        endif
        d = abs(a(j) - b(j))
        if (.not. (d <= 1e-4 * mx)) nbad = nbad + 1
        if (.not. (d <= 1e-3 * abs(b(j)) + 1e-6 * mx)) nbadel = nbadel + 1
        if (.not. (d / mx <= worst)) then
          worst = d / mx
          kw = k
          iw = i
        endif
      end do
    end do
    if (kw > 0) then
      if (kfirst) then
        j = kw + nk*(iw-1)
      else
        j = iw + nc*(kw-1)
      endif
      write(chTmp, '(A,A,A,ES10.3,A,2I9,A,I3,A,I8,A,2ES14.6)') 'GPU chemcol check ', name, ': max rel ', worst, &
           & ' n>1e-4 max, n>1e-3 elem', nbad, nbadel, ' k', kw, ' i', iw, ' gpu,cpu', a(j), b(j)
    else
      write(chTmp, '(A,A,A)') 'GPU chemcol check ', name, ': identical'
    endif
    call msg(chTmp)
  end subroutine ccol_cmp



  !************************************************************************************

  logical function fu_ccol_resident()
    ! transform_maps works on the device maps (run mode of the GPU column chemistry)
    implicit none
    fu_ccol_resident = ccol_state == 1
  end function fu_ccol_resident


  !************************************************************************************

  subroutine ccol_optical_column_depth(mapConc, mapOCD, chemRunSetup, rulesOptDns, ifCpuDone, ifDone)
    ! make_optical_column_depth_map on the GPU from the device mass map and the meteo of this step's
    ! column chemistry. Run mode, before the CPU (ifCpuDone false): fills mapOCD, ifDone. Check mode,
    ! after the CPU (ifCpuDone true): uploads the host masses, compares with mapOCD.
    implicit none
    type(Tmass_map), intent(inout), target :: mapConc, mapOCD
    type(TChemicalRunSetup), intent(in) :: chemRunSetup
    type(Toptical_density_rules), intent(in) :: rulesOptDns
    logical, intent(in) :: ifCpuDone
    logical, intent(out) :: ifDone
    character(len=*), parameter :: sub_name = 'ccol_optical_column_depth'
    integer, dimension(:), allocatable :: psp, popt, emode
    real, dimension(:), allocatable :: ext
    integer(c_int32_t), dimension(:), allocatable, target :: ipsp, ipopt, iemode
    real(c_float), dimension(:), allocatable, target :: fext, tmp
    integer :: ncoef, nopt
    integer(c_int32_t) :: ires
    logical :: ifOk
    type(c_ptr) :: hs

    ifDone = .false.
    if (ccol_state <= 0) return
    if (ifCpuDone .neqv. (ccol_state == 2)) return
    hs = fu_cb5_transport_handle()
    nopt = mapOCD%nSpecies
    if (ccol_ocd_state == 0) then
      ccol_ocd_state = -1
      if (mapOCD%nSrc /= 1 .or. mapOCD%n3d /= 1 .or. mapConc%nSrc /= 1) return
      call ocd_gpu_params(chemRunSetup, rulesOptDns, mapConc%nSpecies, nopt, psp, popt, ext, emode, ncoef, ifOk)
      if (.not. ifOk) then
        call msg_warning('GPU optical column depth not possible: CPU used', sub_name)
        return
      endif
      allocate(ipsp(size(psp)), ipopt(size(popt)), iemode(size(emode)), fext(size(ext)))
      ipsp = psp - 1
      ipopt = popt - 1
      iemode = emode
      fext = ext
      ires = c_ccol_ocd_setup(hs, ccol_cs, int(nopt, c_int32_t), &
                            & int(sum(chemRunSetup%refsTransp2opt(1:mapConc%nSpecies)%nRefSpecies), c_int32_t), &
                            & c_loc(ipsp(1)), c_loc(ipopt(1)), int(ncoef, c_int32_t), c_loc(fext(1)), &
                            & c_loc(iemode(1)))
      if (ires /= 0) return
      ccol_ocd_state = 1
      call msg('GPU optical column depth, optical species:', nopt)
    endif
    if (ccol_ocd_state /= 1) return
    if (ccol_state == 1) then
      if (.not. gpu_maps_dev) ires = c_ccol_map(hs, c_loc(mapConc%arM(1,1,1,1,1)), 1_c_int32_t)
      ires = c_ccol_ocd(hs, ccol_cs, c_loc(mapOCD%arM(1,1,1,1,1)))
      if (ires /= 0) then
        call set_error('ccol_ocd failed', sub_name)
        return
      endif
      ifDone = .true.
    else
      allocate(tmp(nopt * ccol_ncol))
      ires = c_ccol_map(hs, c_loc(mapConc%arM(1,1,1,1,1)), 1_c_int32_t)
      ires = ires + c_ccol_ocd(hs, ccol_cs, c_loc(tmp(1)))
      call ccol_cmp('optical column depth', tmp, mapOCD%arM(1:nopt,1:1,1:1,1:mapOCD%nx,1:mapOCD%ny), &
                  & nopt, ccol_ncol, .true.)
      if (ires /= 0) call set_error('ccol_ocd failed', sub_name)
    endif
  end subroutine ccol_optical_column_depth


  !************************************************************************************
  !
  ! Meteo columns of the GPU column chemistry built on the GPU (SILAM_GPU_CMET)
  !
  !************************************************************************************

  subroutine cmet_gpu_setup(meteo_input, met_buf, disp_buf, pHorizInterpStruct, pVertInterpStruct, &
                          & ifHorizInterp, ifVertInterp, nx, ny)
    ! Sort the quantities (meteo 3D interpolated, dispersion 3D, host), horizontal weights, buffers
    implicit none
    type(Tmeteo_input), intent(in) :: meteo_input
    type(Tfield_buffer), pointer :: met_buf, disp_buf
    type(THorizInterpStruct), intent(in) :: pHorizInterpStruct
    type(TVertInterpStruct), intent(in) :: pVertInterpStruct
    logical, intent(in) :: ifHorizInterp, ifVertInterp
    integer, intent(in) :: nx, ny
    integer :: iQ, nq, kind, ncol, nz, ix, iy, i1d, ch
    integer, dimension(:), allocatable :: kinds
    integer(c_int32_t), dimension(:), allocatable, target :: q
    real(c_float), dimension(:,:), allocatable, target :: wh
    logical :: ok
    character(len=*), parameter :: sub_name = 'cmet_gpu_setup'

    nq = meteo_input%nQuantities
    ncol = nx * ny
    nz = ccol_nz
    allocate(kinds(nq), cmet_iq(nq), q(max(nq,1)))
    do iQ = 1, nq     ! 1 meteo 3D, 2 dispersion 3D, 3 host
      kinds(iQ) = 3
      if (fu_multi_level_quantity(meteo_input%quantity(iQ))) then
        if (meteo_input%q_type(iQ) == meteo_dynamic_flag .or. meteo_input%q_type(iQ) == meteo_single_time_flag) then
          if (met_buf%p4d(meteo_input%idx(iQ))%past%p2d(1)%ifReady) kinds(iQ) = 1
        else
          if (disp_buf%p4d(meteo_input%idx(iQ))%past%p2d(1)%ifReady) kinds(iQ) = 2
        endif
      endif
    end do
    cmet_n3 = count(kinds == 1)
    cmet_nd = count(kinds == 2)
    cmet_n2 = count(kinds == 3)
    nq = 0
    do kind = 1, 3
      do iQ = 1, meteo_input%nQuantities
        if (kinds(iQ) == kind) then
          nq = nq + 1
          cmet_iq(nq) = iQ
          q(nq) = iQ - 1
        endif
      end do
    end do
    cmet_nhc = 1
    if (ifHorizInterp) cmet_nhc = pHorizInterpStruct%nCoefs
    cmet_nvc = 1
    ok = .true.
    if (ifVertInterp .and. cmet_n3 > 0) then
      cmet_nvc = pVertInterpStruct%nCoefs
      ok = associated(pVertInterpStruct%indLev) .and. associated(pVertInterpStruct%weight)
      if (ok) ok = size(pVertInterpStruct%indLev, 2) == nx .and. size(pVertInterpStruct%indLev, 3) == ny .and. &
                 & size(pVertInterpStruct%indLev, 4) >= nz
    endif
    if (.not. ok) then
      call msg_warning('GPU meteo columns not applicable (vertical interpolation): using the CPU', sub_name)
      cmet_mode = 0
      return
    endif
    allocate(wh(cmet_nhc, ncol))
    do iy = 1, ny
      do ix = 1, nx
        i1d = ix + (iy-1)*nx
        do ch = 1, cmet_nhc
          if (ifHorizInterp) then
            wh(ch, i1d) = pHorizInterpStruct%weight(ch, ix, iy)
          else
            wh(ch, i1d) = 1.
          endif
        end do
      end do
    end do
    allocate(cmet_g(max(1, 2*cmet_nhc*cmet_nvc*ncol*nz*cmet_n3)), cmet_d(max(1, 2*ncol*nz*cmet_nd)), &
           & cmet_wv(cmet_nvc*ncol*nz), cmet_v2(max(1, ncol*cmet_n2)))
    if (c_cmet_setup(fu_cb5_transport_handle(), ccol_cs, int(cmet_n3, c_int32_t), int(cmet_nd, c_int32_t), &
                   & int(cmet_n2, c_int32_t), int(cmet_nhc, c_int32_t), int(cmet_nvc, c_int32_t), &
                   & c_loc(q), c_loc(wh)) /= 0) then
      call msg_warning('GPU meteo columns could not be set up (GPU memory?): using the CPU', sub_name)
      deallocate(cmet_g, cmet_d, cmet_wv, cmet_v2)
      cmet_mode = 0
      return
    endif
    cmet_key = -1.
    call msg('GPU meteo columns, mode, meteo 3D, dispersion 3D, host, coefficients horizontal, vertical:', &
           & (/cmet_mode, cmet_n3, cmet_nd, cmet_n2, cmet_nhc, cmet_nvc/))
  end subroutine cmet_gpu_setup


  !************************************************************************************

  subroutine cmet_gpu_refresh(meteo_input, met_buf, disp_buf, pHorizInterpStruct, pVertInterpStruct, &
                            & ifHorizInterp, ifVertInterp, nx, ny)
    ! Past and future source values of every cell gathered and uploaded when the buffers move on
    implicit none
    type(Tmeteo_input), intent(in) :: meteo_input
    type(Tfield_buffer), pointer :: met_buf, disp_buf
    type(THorizInterpStruct), intent(in) :: pHorizInterpStruct
    type(TVertInterpStruct), intent(in) :: pVertInterpStruct
    logical, intent(in) :: ifHorizInterp, ifVertInterp
    integer, intent(in) :: nx, ny
    real(kind=8), dimension(12) :: key
    integer :: ncol, nz, i, iQ, ix, iy, i1d, iLev, cv, ch, k, cell, o, idx
    integer(c_int32_t) :: ires
    type(c_ptr) :: hs

    ncol = nx * ny
    nz = ccol_nz
    key = 0.
    key(1) = silja_time_to_real8(met_buf%time_past)
    key(2) = silja_time_to_real8(met_buf%time_future)
    key(3) = silja_time_to_real8(disp_buf%time_past)
    key(4) = silja_time_to_real8(disp_buf%time_future)
    if (ifVertInterp .and. cmet_n3 > 0) key(5) = silja_time_to_real8(pVertInterpStruct%lastCoefUpdate)
    if (cmet_n3 > 0) then
      idx = meteo_input%idx(cmet_iq(1))
      key(6) = real(transfer(c_loc(met_buf%p4d(idx)%past%p2d(1)%ptr(1)), 0_c_intptr_t), 8)
      key(7) = real(transfer(c_loc(met_buf%p4d(idx)%future%p2d(1)%ptr(1)), 0_c_intptr_t), 8)
    endif
    if (cmet_nd > 0) then
      idx = meteo_input%idx(cmet_iq(cmet_n3 + 1))
      key(8) = real(transfer(c_loc(disp_buf%p4d(idx)%past%p2d(1)%ptr(1)), 0_c_intptr_t), 8)
      key(9) = real(transfer(c_loc(disp_buf%p4d(idx)%future%p2d(1)%ptr(1)), 0_c_intptr_t), 8)
    endif
    if (all(key == cmet_key)) return
    call msg('GPU meteo columns: gathering the past and future fields')
    !$OMP PARALLEL DO collapse(2) DEFAULT(SHARED) PRIVATE(ix, iy, i1d, i, iQ, idx, iLev, cv, ch, k, cell, o)
    do iy = 1, ny
      do ix = 1, nx
        i1d = ix + (iy-1)*nx
        do iLev = 1, nz
          do cv = 1, cmet_nvc
            o = ((iLev-1)*ncol + i1d - 1)*cmet_nvc + cv
            if (ifVertInterp .and. cmet_n3 > 0) then
              cmet_wv(o) = pVertInterpStruct%weight(cv, ix, iy, iLev)
            else
              cmet_wv(o) = 1.
            endif
          end do
          do i = 1, cmet_n3
            idx = meteo_input%idx(cmet_iq(i))
            do cv = 1, cmet_nvc
              k = iLev
              if (ifVertInterp) k = pVertInterpStruct%indLev(cv, ix, iy, iLev)
              do ch = 1, cmet_nhc
                if (ifHorizInterp) then
                  cell = pHorizInterpStruct%indX(ch, ix, iy) + (pHorizInterpStruct%indY(ch, ix, iy) - 1) * nx_meteo
                else
                  cell = ix + (iy-1) * nx_meteo
                endif
                o = (((((i-1)*nz + iLev-1)*ncol + i1d-1)*cmet_nvc + cv-1)*cmet_nhc + ch-1)*2 + 1
                cmet_g(o) = met_buf%p4d(idx)%past%p2d(k)%ptr(cell)
                cmet_g(o+1) = met_buf%p4d(idx)%future%p2d(k)%ptr(cell)
              end do
            end do
          end do
          do i = 1, cmet_nd
            idx = meteo_input%idx(cmet_iq(cmet_n3 + i))
            o = (((i-1)*nz + iLev-1)*ncol + i1d-1)*2 + 1
            cmet_d(o) = disp_buf%p4d(idx)%past%p2d(iLev)%ptr(i1d)
            cmet_d(o+1) = disp_buf%p4d(idx)%future%p2d(iLev)%ptr(i1d)
          end do
        end do
      end do
    end do
    !$OMP END PARALLEL DO
    hs = fu_cb5_transport_handle()
    ires = c_cmet_put(hs, ccol_cs, 0_c_int32_t, c_loc(cmet_g)) + c_cmet_put(hs, ccol_cs, 1_c_int32_t, c_loc(cmet_d)) + &
         & c_cmet_put(hs, ccol_cs, 2_c_int32_t, c_loc(cmet_wv))
    if (ires /= 0) then
      call set_error('GPU meteo columns: upload failed', 'cmet_gpu_refresh')
      return
    endif
    cmet_key = key
  end subroutine cmet_gpu_refresh


  !************************************************************************************

  subroutine cmet_gpu_compare(meteo_input, hs)
    ! Check mode: the device met record against the host one (ccol_met), per quantity
    implicit none
    type(Tmeteo_input), intent(in) :: meteo_input
    type(c_ptr), intent(in) :: hs
    real(c_float), dimension(:,:,:), allocatable, target :: gm
    integer :: iQ, nd
    real :: dmax

    allocate(gm(ccol_nmet, ccol_nz, ccol_ncol))
    if (c_cmet_get(hs, ccol_cs, c_loc(gm)) /= 0) then
      call set_error('cmet_get failed', 'cmet_gpu_compare')
      return
    endif
    do iQ = 1, meteo_input%nQuantities
      nd = count(gm(iQ,:,:) /= ccol_met(iQ,:,:))
      dmax = maxval(abs(gm(iQ,:,:) - ccol_met(iQ,:,:)) / max(abs(ccol_met(iQ,:,:)), 1e-30))
      call msg('GPU meteo columns check ' // trim(fu_quantity_short_string(meteo_input%quantity(iQ))) // &
             & ': differing values, max relative difference', nd, dmax)
    end do
  end subroutine cmet_gpu_compare

end module chemistry_manager
