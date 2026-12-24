module chem_dep_cbm5_SOA
  use, intrinsic :: iso_c_binding
  !
  ! This module contains full description of the DMAT-based SOx chemistry and deposition.
  ! To be exact, there is a description of the SO2 and SO4=, removal computation - both
  ! dry and wet.
  !
  ! One type, which explains how this stuff has to be treated is Tchem_rules_S_DMAT,
  ! which contains all necessary rules for the operation, including the types
  ! of the functions used for the computations. This type is used 
  ! only here and is not seen from outside, except for the command "create".
  !
  ! All units: SI, unless otherwise stated
  !
  ! Code owner Mikhail Sofiev mikhail.sofiev@fmi.fi
  !
  ! Language: ANSI FORTRAN-90 (or close to it)
  !
  use cbm5_SOA_interface
  use cocktail_basic
  use cbm5_SOA_Global, only : fix, rconst
  use cbm5_SOA_Parameters !R.H. 10Jan2018 for adjusting the accuracy for different species!
  !$use omp_lib

  implicit none
  private

  public set_chem_rules_cbm5_SOA
  public cb5_gpu_col_params, fu_cb5_ch4_base   ! GPU column chemistry
  public set_missing
  
  public registerSpeciescbm5_SOA
  public inventory_cbm5_SOA
  public transform_cbm5_SOA
  public transform_cbm5_SOA_adj

  public cbm5_SOA_input_needs
  public prepare_step_cbm5_SOA
  
  ! inherited from the interface
  public init_chemicals_cbm5_SOA

  !
  ! Private routines of the sulphur DMAT cocktail and chemical rules
  !
  private set_miss_chem_rules_cbm5_SOA

  interface set_missing
    module procedure set_miss_chem_rules_cbm5_SOA
  end interface

  public fu_tla_size_cbm5_SOA


  type Tchem_rules_cbm5_SOA
     private
     logical :: defined = .false.
     integer, dimension(20) :: kpp_icntrl
     ! solver relative tolerance
     real(precision_cbm5_SOA), dimension(num_species_cbm5_SOA) :: kpp_rtol
     ! solver absolute tolerance, solver units
     real(precision_cbm5_SOA), dimension(num_species_cbm5_SOA) :: kpp_atol
     ! the rcntrl doesn't work here: it is updated per cell
     !real, dimension(num_species_cbm5_SOA) :: kpp_rcntrl
     real :: ASOA_aging, BSOA_aging, IVOC_aging, ifMTprods !NOTE: SOA specific
     !real :: MCF_factor !Extra factor for CH3CCl3+OH reaction rate!
     integer :: SSP_scenario !Future SSP scenario for CH4 and CO2 concentrations for 2015->. 
  end type Tchem_rules_cbm5_SOA
  
  public Tchem_rules_cbm5_SOA


  !
  ! The mark of this transformation module:
  !
  integer, parameter, public :: transformation_cbm5_SOA = 5013
  ! an argument to the solver. Set initially except for the parameter which defined
  ! initial internal step: this is set for each cell according to the previous value.
  real(precision_cbm5_SOA), dimension(20), private, save :: kpp_rcntrl
  !$OMP THREADPRIVATE(kpp_rcntrl)

  real, parameter, private :: mol2molec = avogadro*1e-6

  integer, private, pointer :: ind_tempr, ind_press, ind_cloud_covr, ind_spec_hum
  integer, private, save :: iNO, iXO2, iHO2 !NOTE: SOA specific

  ! GPU port test harness: dump real per-cell solver inputs/outputs of one chemistry call.
  ! Controlled by env SILAM_CB5_DUMP_CALL (1-based call number) and SILAM_CB5_DUMP_FILE.
  public cb5_dump_control
  logical, private, save :: cb5_dump_now = .false., cb5_dump_header = .false.
  integer, private, save :: cb5_dump_unit = -1, cb5_dump_icall = 0, cb5_dump_target = -2
  integer, dimension(4), private, save :: cb5_dump_targets = -1

  ! ---------------- GPU solver (silam-gpu libcb5, Mojo): env SILAM_GPU_CHEM=1 ----------------
  ! transform_maps runs in two passes: pass 1 packs every cell (transform_cbm5_SOA with gpu_icell),
  ! cb5_gpu_run integrates all cells on the GPU, pass 2 unpacks (cb5_gpu_unpack_cell).
  public fu_cb5_gpu_wanted, cb5_gpu_setup, cb5_gpu_run, cb5_gpu_unpack_cell
  public cb5_set_transport_handle, fu_cb5_gpu_handle
  public cb5_gpu_pinned, fu_cb5_transport_handle
  include 'cbm5_SOA_gpu_nphoto.inc'
  integer, private, save :: gpu_wanted = -1
  type(c_ptr), private, save :: gpu_h = c_null_ptr
  logical, public, save :: gpu_maps_dev = .false.  ! the device holds the newest transport maps (host copy stale)
  type(c_ptr), private, save :: gpu_hs_transport = c_null_ptr  ! the GPU transport state (same device context)
  integer, private, save :: gpu_nmax = 0
  real(c_float), private, pointer, save :: g_conc(:,:) => null(), g_fix(:,:) => null(), &
       & g_met(:,:) => null(), g_photo(:,:) => null(), g_hst(:) => null(), g_vol(:) => null()
  integer(c_int32_t), private, pointer, save :: g_stat(:) => null()
  real(c_double), private, pointer, save :: g_gsum(:) => null()
  interface
    function c_cb5_create(nmax) bind(C, name='cb5_create') result(h)
      import :: c_ptr, c_int64_t
      integer(c_int64_t), value :: nmax
      type(c_ptr) :: h
    end function
    function c_cb5_create_shared(hs, nmax) bind(C, name='cb5_create_shared') result(h)
      import :: c_ptr, c_int64_t
      type(c_ptr), value :: hs
      integer(c_int64_t), value :: nmax
      type(c_ptr) :: h
    end function
    function c_cb5_host_ptr(h, which) bind(C, name='cb5_host_ptr') result(p)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: h
      integer(c_int32_t), value :: which
      type(c_ptr) :: p
    end function
    function c_cb5_set_params(h, atol, rtol, hmin, asoa, bsoa, ivoc, ifmt) bind(C, name='cb5_set_params') result(r)
      import :: c_ptr, c_float, c_int32_t
      type(c_ptr), value :: h
      real(c_float), dimension(*) :: atol, rtol
      real(c_float), value :: hmin, asoa, bsoa, ivoc, ifmt
      integer(c_int32_t) :: r
    end function
    function c_cb5_run_pinned(h, n, dt) bind(C, name='cb5_run_pinned') result(r)
      import :: c_ptr, c_int64_t, c_float, c_int32_t
      type(c_ptr), value :: h
      integer(c_int64_t), value :: n
      real(c_float), value :: dt
      integer(c_int32_t) :: r
    end function
    function c_cb5_nvar() bind(C, name='cb5_nvar') result(r)
      import :: c_int32_t
      integer(c_int32_t) :: r
    end function
    function c_cb5_nphoto() bind(C, name='cb5_nphoto') result(r)
      import :: c_int32_t
      integer(c_int32_t) :: r
    end function
  end interface


CONTAINS



  !************************************************************************************

  logical function fu_cb5_gpu_wanted()
    implicit none
    character(len=32) :: chEnv
    integer :: istat
    if (gpu_wanted < 0) then
      gpu_wanted = 0
      call get_environment_variable('SILAM_GPU_CHEM', chEnv, status=istat)
      if (istat == 0 .and. trim(chEnv) == '1') gpu_wanted = 1
      if (gpu_wanted == 1) call msg('CB5_SOA chemistry: GPU solver (silam-gpu libcb5) requested')
    endif
    fu_cb5_gpu_wanted = (gpu_wanted == 1)
  end function fu_cb5_gpu_wanted

  !************************************************************************************

  subroutine cb5_set_transport_handle(hs)
    ! The GPU transport state: the solver is then created on its device context
    implicit none
    type(c_ptr), intent(in) :: hs
    gpu_hs_transport = hs
  end subroutine cb5_set_transport_handle

  !************************************************************************************

  function fu_cb5_gpu_handle() result(h)
    implicit none
    type(c_ptr) :: h
    h = gpu_h
  end function fu_cb5_gpu_handle

  !************************************************************************************

  subroutine cb5_gpu_setup(rules, ncells)
    ! Create the GPU solver for ncells cells (once) and map its pinned host arrays
    implicit none
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules
    integer, intent(in) :: ncells
    integer(c_int32_t) :: r
    real(c_float), dimension(num_species_cbm5_SOA) :: atol, rtol
    if (c_associated(gpu_h) .and. ncells <= gpu_nmax) return
    if (c_associated(gpu_h)) then
      call set_error('GPU solver already created for fewer cells', 'cb5_gpu_setup')
      return
    endif
    if (c_cb5_nvar() /= num_species_cbm5_SOA .or. c_cb5_nphoto() /= gpu_nphoto_expected) then
      call msg('GPU lib nvar, nphoto:', int(c_cb5_nvar()), int(c_cb5_nphoto()))
      call set_error('GPU library does not match this cbm5_SOA mechanism', 'cb5_gpu_setup')
      return
    endif
    if (c_associated(gpu_hs_transport)) then
      gpu_h = c_cb5_create_shared(gpu_hs_transport, int(ncells, c_int64_t))
    else
      gpu_h = c_cb5_create(int(ncells, c_int64_t))
    endif
    if (.not. c_associated(gpu_h)) then
      call msg_warning('GPU chemistry could not be created (GPU memory?): using the CPU', 'cb5_gpu_setup')
      gpu_wanted = 0
      return
    endif
    gpu_nmax = ncells
    call c_f_pointer(c_cb5_host_ptr(gpu_h, 0_c_int32_t), g_conc, [ncells, num_species_cbm5_SOA])
    call c_f_pointer(c_cb5_host_ptr(gpu_h, 1_c_int32_t), g_fix, [ncells, num_fixed_cbm5_SOA])
    call c_f_pointer(c_cb5_host_ptr(gpu_h, 2_c_int32_t), g_met, [ncells, 5])
    call c_f_pointer(c_cb5_host_ptr(gpu_h, 3_c_int32_t), g_photo, [ncells, gpu_nphoto_expected])
    call c_f_pointer(c_cb5_host_ptr(gpu_h, 4_c_int32_t), g_hst, [ncells])
    call c_f_pointer(c_cb5_host_ptr(gpu_h, 5_c_int32_t), g_vol, [ncells])
    call c_f_pointer(c_cb5_host_ptr(gpu_h, 6_c_int32_t), g_stat, [ncells])
    call c_f_pointer(c_cb5_host_ptr(gpu_h, 7_c_int32_t), g_gsum, [num_species_cbm5_SOA])
    atol = rules%kpp_atol
    rtol = rules%kpp_rtol
    r = c_cb5_set_params(gpu_h, atol, rtol, 1.0e-3_c_float, rules%ASOA_aging, rules%BSOA_aging, &
                       & rules%IVOC_aging, rules%ifMTprods)
    if (r /= 0) call set_error('cb5_set_params failed', 'cb5_gpu_setup')
    call msg('CB5_SOA GPU solver created, cells:', ncells)
  end subroutine cb5_gpu_setup

  !************************************************************************************

  subroutine cb5_gpu_run(ncells, timestep_sec, garbage_mass)
    ! Integrate all packed cells; add the integrator garbage (moles) to garbage_mass(1:num_species)
    implicit none
    integer, intent(in) :: ncells
    real, intent(in) :: timestep_sec
    real, dimension(:), intent(inout) :: garbage_mass
    integer(c_int32_t) :: r
    r = c_cb5_run_pinned(gpu_h, int(ncells, c_int64_t), real(timestep_sec, c_float))
    if (r /= 0) then
      call set_error('GPU chemistry solver failed', 'cb5_gpu_run')
      return
    endif
    garbage_mass(1:num_species_cbm5_SOA) = garbage_mass(1:num_species_cbm5_SOA) + &
                                         & real(g_gsum(1:num_species_cbm5_SOA) / mol2molec)
  end subroutine cb5_gpu_run

  !************************************************************************************

  subroutine pack_photo(icell, photo)
    use photolysis
    implicit none
    integer, intent(in) :: icell
    real(precision_cbm5_SOA), dimension(:), intent(in) :: photo
    include 'cbm5_SOA_gpu_photo.inc'
  end subroutine pack_photo

  !************************************************************************************

  subroutine cb5_gpu_unpack_cell(vSp, garbage, h_start, icell, print_it)
    ! Pass 2: what transform_cbm5_SOA does after the rosenbrock call, with the GPU result.
    ! The integrator garbage itself is summed on the GPU (cb5_gpu_run).
    implicit none
    real(precision_cbm5_SOA), dimension(:), intent(inout) :: vSp
    real, dimension(:), intent(inout) :: garbage
    real, intent(inout) :: h_start
    integer, intent(in) :: icell
    logical, intent(out) :: print_it
    real, dimension(num_species_cbm5_SOA) :: garbage_local
    integer :: i, ierr

    print_it = .false.
    vSp(1:num_species_cbm5_SOA) = g_conc(icell, 1:num_species_cbm5_SOA) / mol2molec
    garbage_local = 0.0
    do i = 1, num_species_cbm5_SOA
      if (vSp(i) < 0.) then
        if (vSp(i) > -1e-11) then
          call msg('Concentration between -1e-11 and 0.0 after chemistry'+ &
                 & fu_str(species_cbm5_SOA(i)),vSp(i))
        else if (vSp(i) > -1e-9) then
          call msg('Concentration between -1e-9 and -1e-11 after chemistry'+ &
                 & fu_str(species_cbm5_SOA(i)),vSp(i))
        else if (vSp(i) > -1e-8) then
          call msg_warning('Concentration between -1e-8 and -1e-9 after chemistry, species:' + &
                         & fu_str(species_cbm5_SOA(i)) + '_' + fu_str(vSp(i)), &
                         & 'transform_cbm5_SOA')
        else
          call msg_warning('Something somewhere went terribly wrong...(iSp,vSp)'+ &
                         & fu_str(species_cbm5_SOA(i)) + '_' + fu_str(vSp(i)), &
                         & 'transform_cbm5_SOA')
        end if
        print_it = .true.
        garbage_local(i) = garbage_local(i) + vSp(i)
        vSp(i) = 0.0
      end if
    end do
    garbage(1:num_species_cbm5_SOA) = garbage(1:num_species_cbm5_SOA) + garbage_local(1:num_species_cbm5_SOA)
    ierr = g_stat(icell)
    if (ierr < 0) then
      call msg_warning('The GPU integrator had an error:' + fu_str(ierr), 'cb5_gpu_unpack_cell')
      call msg('h_start on entry:', h_start)
      call set_error('The integrator had an error', 'cb5_gpu_unpack_cell')
      print_it = .true.
    endif
    h_start = g_hst(icell)
  end subroutine cb5_gpu_unpack_cell

  !************************************************************************************

  subroutine cb5_dump_control()
    ! Called once per transform_maps (forward) from the serial part
    implicit none
    character(len=512) :: chEnv
    integer :: istat
    if (cb5_dump_target == -2) then
      cb5_dump_target = -1
      call get_environment_variable('SILAM_CB5_DUMP_CALL', chEnv, status=istat)
      if (istat == 0) read(chEnv, *, iostat=istat) cb5_dump_targets
    endif
    cb5_dump_icall = cb5_dump_icall + 1
    if (cb5_dump_now) then
      close(cb5_dump_unit)
      cb5_dump_now = .false.
      call msg('CB5 dump closed after call', cb5_dump_icall - 1)
    endif
    if (any(cb5_dump_targets == cb5_dump_icall)) then
      call get_environment_variable('SILAM_CB5_DUMP_FILE', chEnv)
      open(newunit=cb5_dump_unit, file=trim(chEnv)//'_'//trim(fu_str(cb5_dump_icall))//'.bin', &
         & access='stream', form='unformatted', status='replace')
      cb5_dump_now = .true.
      cb5_dump_header = .false.
      call msg('CB5 dump started at call', cb5_dump_icall)
    endif
  end subroutine cb5_dump_control

  !************************************************************************************

  subroutine prepare_step_cbm5_SOA(if_report_rates, photoarr)
    implicit none
    logical, optional, intent(in) :: if_report_rates
    real, dimension(:), optional, intent(in) :: photoarr
    character(len=*), parameter :: sub_name = 'prepare_step_cbm5_SOA'
    real :: cAir
    
    call set_const_rates_cbm5_SOA()
    kpp_rcntrl = 0.0
    kpp_rcntrl(1) = 1.0e-3 ! 1 ms minimum step length
    if (present(if_report_rates)) then
      if (fu_fails(present(photoarr), 'Need photoarr to report_rates', sub_name)) return
      if (if_report_rates) then
        ! arguments below need to be matched with those in kpp_interface!
        cAir = 101325.0 / (300.0 * gas_constant_uni) * mol2molec 
        call set_rates_cbm5_SOA(photoarr, temp=300.0, cAir=cAir, press=101325.0, cH2O=0.01&
                             &, soa_b=0.0, ASOA_aging=0.0, BSOA_aging=0.0, IVOC_aging=0.0, ifMTprods=0.0&
        !                     &, MCF_factor=1.0&
	                       &)	
        call report_rates_cbm5_SOA()
      end if
    end if
  end subroutine prepare_step_cbm5_SOA


  subroutine inventory_cbm5_SOA(rules, &
                               & speciesEmis, speciesTransp, speciesShortlived, speciesAerosol,&
                               & nSpeciesEmis, nSpeciesTransp, nSpeciesShortlived, nSpeciesAerosol, &
                               & iClaimedSpecies)
    implicit none
    !
    ! The list of species + claiming the species. Call the routine from interface, but
    ! without rules which is not known there.
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules
    type(silam_species), dimension(:), pointer :: speciesEmis, speciesTransp, speciesShortlived, &
                                                & speciesAerosol
    integer, intent(in) :: nSpeciesEmis
    integer, intent(inout) :: nspeciesTransp, nspeciesShortlived, nspeciesAerosol
    integer, dimension(:), intent(inout) :: iClaimedSpecies

    ! Local variables
    integer :: iEmis

    call inventory_int(transformation_cbm5_SOA, speciesEmis, &
                     & speciesTransp, speciesShortlived, speciesAerosol,&
                     & nSpeciesEmis, nSpeciesTransp, nSpeciesShortlived, nSpeciesAerosol, &
                     & iClaimedSpecies)

  end subroutine inventory_cbm5_SOA


  !************************************************************************************

  subroutine registerSpeciescbm5_SOA(rules, &
                                    & speciesTransp, speciesShortlived, speciesAerosol,&
                                    & nspeciesTransp, nspeciesShortlived, nspeciesAerosol)
    !
    ! The integrator requires fixed indices for the species. At this
    ! point, we just check that the transport species follow this ordering.
    implicit none
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules
    type(silam_species), dimension(:), pointer :: speciesTransp, speciesShortlived, &
                                                & speciesAerosol
    integer, intent(in) :: nspeciesTransp, nspeciesShortlived, nspeciesAerosol
    
    ! Local variable
    integer :: i

    call register_species_int(speciesTransp, speciesShortlived, speciesAerosol,&
    !                     & nspeciesTransp, nspeciesShortlived, nspeciesAerosol)                !Without SOA
                         & nspeciesTransp, nspeciesShortlived, nspeciesAerosol,iNO, iXO2, iHO2) !With SOA
    
  end subroutine registerSpeciescbm5_SOA


  !*****************************************************************

  subroutine cbm5_SOA_input_needs(rules, metdat)
    !
    ! Returns input needs for the transformation routine. Change if needed.  
    ! 
    implicit none

    ! Imported parameters
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules
    type(Tmeteo_input), intent(out), target :: metdat

    ! Local variables
    integer :: iStat, nq

    if (.not. rules%defined) then
      call set_error('Undefined cbm5_SOA rules', 'cbm5_SOA_input_needs')
      return
    end if

    metdat = meteo_input_empty
    metdat%nQuantities = 4

    metdat%quantity(1) = temperature_flag
    metdat%q_type(1) = meteo_dynamic_flag
    ind_tempr => metdat%idx(1)

    metdat%quantity(2) = pressure_flag
    metdat%q_type(2) = meteo_dynamic_flag
    ind_press => metdat%idx(2)

    metdat%quantity(3) = total_cloud_cover_flag
    metdat%q_type(3) = meteo_dynamic_flag
    ind_cloud_covr => metdat%idx(3)
    
    metdat%quantity(4) = specific_humidity_flag
    metdat%q_type(4) = meteo_dynamic_flag
    ind_spec_hum => metdat%idx(4)

    metdat%defined = silja_true

  end subroutine cbm5_SOA_input_needs

  !***********************************************************************

  subroutine set_miss_chem_rules_cbm5_SOA(rules)
    implicit none
    type(Tchem_rules_cbm5_SOA), intent(out) :: rules

    rules%defined = .false.

  end subroutine set_miss_chem_rules_cbm5_SOA
  
  !***********************************************************************

  subroutine set_chem_rules_cbm5_SOA(nlSetup, rules)
    !
    ! Creates the set of rules, in accordance with which the computations are to
    ! be made. Input - SILAM namelist
    ! Taking this chance, let's also set once-and-forever a few chemical coefficients
    !
    implicit none

    ! Imported parameter
    type(Tsilam_namelist), intent(in) :: nlSetup 
    type(Tchem_rules_cbm5_SOA) :: rules

    ! Local variables
    integer :: i, jTmp, ierr
    real :: fTempr, z, ratio_K_prod, ratio_K_loss, f300_T, fRelatDensity, fRelatPress, fRelatTempr
    CHARACTER(len=*), PARAMETER :: sub_name = 'set_chem_rules_cbm5_SOA'

    !
    ! Stupidity checking
    !
    rules%defined = .false.
    if(.not.defined(nlSetup))then
      call set_error('Undefined namelist given', sub_name)
      return
    endif
    
    rules%kpp_icntrl = 0 ! all default, except:
    rules%kpp_icntrl(1) = 1 ! autonomous system
    !rules%kpp_icntrl(4) = 900*1000 ! max number of sub-steps: enough for 15 minutes

    ! The error tolerances. Inside the KPP intergrator, the error is computed something
    ! like err = |y_i+1 - y_i| / scale, where scale = atol + rtol*y.  We can set rtol as
    ! high as we tolerate, but it seems that atol has better be small in order to avoid
    ! negative concentrations.
    rules%kpp_atol = 3e-15*mol2molec  !R.H. New more accurate values. Otherwise negative garbage may appear.
    rules%kpp_rtol = 0.0001           !R.H. New more accurate values. Otherwise negative garbage may appear.
    !R.H. Improving the atol for specific species. NOTE: These are specific for strato/strato_SOA.
    !rules%kpp_atol(ind_Br2)  = 1e-18*mol2molec  !Only for strato/strato_SOA
    !rules%kpp_atol(ind_Br)   = 1e-17*mol2molec  !Only for strato/strato_SOA
    !rules%kpp_atol(ind_BrCl) = 1e-17*mol2molec  !Only for strato/strato_SOA
    !rules%kpp_atol(ind_Cl2)  = 1e-16*mol2molec  !Only for strato/strato_SOA
    !rules%kpp_atol(ind_OClO) = 2e-17*mol2molec  !Only for strato/strato_SOA
    rules%kpp_atol(ind_O1D)  = 1e-16*mol2molec
    rules%kpp_atol(ind_NO)   = 1e-16*mol2molec
    rules%kpp_atol(ind_NO2)  = 1e-16*mol2molec
    rules%kpp_atol(ind_C2O3) = 5e-17*mol2molec
    !rules%kpp_atol(ind_BrO)  = 1e-16*mol2molec   !Only for strato/strato_SOA
    !rules%kpp_atol(ind_Cl)   = 1e-17*mol2molec   !Only for strato/strato_SOA
    rules%kpp_atol(ind_O)    = 1e-15*mol2molec
    !!!rules%kpp_atol(ind_BrNO2)= 1e-16*mol2molec
    !rules%kpp_atol(ind_Cl2O2)= 1e-15*mol2molec   !Only for strato/strato_SOA
    select case (fu_content(nlSetup, 'cbm_tolerance'))
         case ('FAST')
            call msg("Using fast (aka old v55 tolerances) for cbm5_SOA")
            rules%kpp_atol = 1e-12*mol2molec !old ver5.5
            rules%kpp_rtol = 0.01            !old ver5.5
         case ('LOW')
            call msg("Using low tolerances for cbm5_SOA")
            rules%kpp_atol = 3e-13*mol2molec
            rules%kpp_rtol = 0.003
         case ('MODERATE')
            call msg("Using moderate tolerances for cbm5_SOA")
            rules%kpp_atol = 1e-13*mol2molec
            rules%kpp_rtol = 0.001
         case ('HIGH')
            call msg("Using high tolerances for cbm5_SOA")
            rules%kpp_atol = 2e-14*mol2molec
            rules%kpp_rtol = 0.0003
         case ('STRICT')
            call msg("Using strict tolerances for cbm5_SOA")
         case ('')
           call msg_warning("cbm_tolerance can be FAST, LOW, MODERATE, HIGH or STRICT")
           call msg("STRICT tolerances are used")
         case default
           call set_error("Strange cbm_tolerance", sub_name)
    end select

    call init_solver(rules%kpp_icntrl, ierr)
    if (fu_fails(ierr == 0, 'Error initializing solver', sub_name)) return
    call init_solver_adj(rules%kpp_icntrl, ierr)
    if (fu_fails(ierr == 0, 'Error initializing adjoint solver', sub_name)) return

    !Next are specific to SOA only:
    rules%BSOA_aging = fu_content_real(nlSetup, 'biogenic_SOA_aging_rate')
    if(rules%BSOA_aging .eps. real_missing)then
      call set_error('Failed to find biogenic_SOA_aging_rate', sub_name)
      return
    endif
    call msg('Aging rate for biogenic SOA', rules%BSOA_aging)

    rules%ASOA_aging = fu_content_real(nlSetup, 'anthropogenic_SOA_aging_rate')
    if(rules%ASOA_aging .eps. real_missing)then
      call set_error('Failed to find anthropogenic_SOA_aging_rate', sub_name)
      return
    endif
    call msg('Aging rate for anthropogenic SOA', rules%ASOA_aging)

    rules%IVOC_aging = fu_content_real(nlSetup, 'intermediate_volatility_OC_aging_rate')
    if(rules%IVOC_aging .eps. real_missing)then
      call set_error('Failed to find intermediate_volatility_OC_aging_rate', sub_name)
      return
    endif
    call msg('Aging rate for intermediate volatility OC', rules%IVOC_aging)

    rules%ifMTprods = fu_content_real(nlSetup, 'if_monoterpene_products')
    if(rules%ifMTprods .eps. real_missing)then
      call set_error('Failed to find if_monoterpene_products', sub_name)
      return
    endif
    call msg('Monoterpenes oxydation products', rules%ifMTprods)
    !END: Next are specific to SOA only.

    !Since the OH levels are typically too low in SILAM we make it possible to have an extra factor
    !for the rate of the reaction OH+CH3CCl3 -> products. Needed only for strato.
    !rules%MCF_factor = fu_content_real(nlSetup, 'methylchloroform_OH_rate_factor')
    !if(rules%MCF_factor .eps. real_missing)then
    !  call msg('Failed to find methylchloroform_OH_rate_factor! Using default value 1.0.')
    !  rules%MCF_factor = 1.0
    !endif
    !call msg('Extra rate factor for methylchloroform + OH reaction:', rules%MCF_factor)    

    !Future SSP scenario that determines the CH4 and CO2 levels for years 2015-> 
    select case (fu_content(nlSetup, 'SSP_scenario'))
         case ('SSP126')
            call msg("Using SSP126 future scenario for cbm5_strato_SOA")
            rules%SSP_scenario = 126
         case ('SSP245')
            call msg("Using SSP245 future scenario for cbm5_strato_SOA")
            rules%SSP_scenario = 245
         case ('SSP370')
            call msg("Using SSP370 future scenario for cbm5_strato_SOA")
            rules%SSP_scenario = 370
         case ('')
           call msg_warning("Future scenario (SSP126, SSP245, SSP370) omitted in config.")
           call msg("Using default CO2 and CH4 mixing rations")
           rules%SSP_scenario = int_missing
         case default
            call set_error("Invalid SSP_scenario (can only be SSP126, SSP245, or SSP370)", sub_name)
            return
    end select

    rules%defined = .true.

  end subroutine set_chem_rules_cbm5_SOA


  !***********************************************************************
  subroutine transform_cbm5_SOA(vSp, tla_cell, photo, rules, metdat, timestep_sec, garbage, &
                               & zenith_cos, lat, h_start, now, print_it, gpu_icell, gpu_vol)

    implicit none
    integer, intent(in), optional :: gpu_icell   ! GPU pass 1: pack this cell instead of integrating
    real, intent(in), optional :: gpu_vol        ! cell volume, for the garbage sum on the GPU
    real(precision_cbm5_SOA), dimension(:), intent(inout) :: vSp
    real, dimension(:), pointer :: tla_cell
    real(precision_cbm5_SOA), dimension(:), intent(in) :: photo
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules
    real, dimension(:), intent(in) :: metdat
    real, intent(in) :: timestep_sec
    real, dimension(:), intent(inout) :: garbage
    real, intent(in) :: zenith_cos, lat
    real, intent(inout) :: h_start
    type(silja_time), intent(in) :: now
    logical,  intent(out) :: print_it

    ! Local variables
    real :: tempr, sun, sunD, &
         & fPressure, &
         & fMixing_ratio_2_cnc, &
         & cH2O, cH2, cO2, cCH4, cCO2, fYear, cAir, CH4alt
    real :: SOA_b !With SOA
    integer :: indT, indZ, iSubst, iMode, nSteps, iStep, iHourTmp, jTmp, i
    real, dimension(num_species_cbm5_SOA) :: garbage_local
    integer, save :: iCount = 0
    
    character(len=clen) :: preparation = 'preparation', integration = 'integration'
    ! Moles / m3 -> molecules / cm3
    !
    ! KPP integrator arguments
    !
    integer, dimension(20):: istatus
    real(precision_cbm5_SOA), dimension(20) :: rstatus
    !real, dimension(num_species_cbm5_SOA) :: atol, rtol

    integer :: ierr
    real(precision_cbm5_SOA), dimension(num_species_cbm5_SOA) :: vSp_dump_in
    real :: h_dump_in

    if (associated(tla_cell)) then  !! Store TLA part
        tla_cell(1:num_species_cbm5_SOA)  = vSp(1:num_species_cbm5_SOA)
        tla_cell(num_species_cbm5_SOA + 1) = h_start
    endif

    ! The initial size for the substep taken by the integrator. This is saved from
    ! the previous integration in this gridcell. Saving h_start gives about 50% cut
    ! in computation time for the cb4 transformation.
    if (h_start > 0.0) then
      kpp_rcntrl(3) = h_start
    else
      kpp_rcntrl(3) = 0.0
    end if
    print_it = .false.
    !--------------------------------------------------------------------------------
    !
    ! Get temperature from the meteo buffer
    !
    fPressure = metdat(ind_press)
    tempr = metdat(ind_tempr)
    
    !fLandFr = ptrLandFr(fu_grid_index(nx_meteo, ix, iy, interpCoefMet2DispHoriz, &
    !                                & ifInterpMet2DispHoriz))

    fMixing_ratio_2_cnc = fPressure / (gas_constant_uni * tempr)
    
    ! Fixed species' concentrations
    !
    ! Methane:
    !
    ! Old altitude variation that give somewhat worse fit than the new one below:
    ! It omits the latitude dependence and gives bigger values at high latitudes but underestimates
    ! the mixing ratio at 20-30km altitudes near the equator. 
    !if (fPressure > 0.3*std_pressure_sl) then ! CH4 in ppm, fit for vertical profile
    !  CH4alt = 1.
    !else
    !  CH4alt = 1. - 3.25e4 * (0.35 - fPressure/std_pressure_sl)**10   ! 1 -> 0.1 in stratosphere
    !end if
    ! Apply latitudinal distribution and refine absolute value. R.H. NOTE: THIS IS BUGGY AND OMITTED NOW!
    !CH4alt = CH4alt * (0.65 + 0.52 * (1.-fPressure/std_pressure_sl) * cos(lat * Pi / 180.0))
    !
    ! New altitude profile based on E.M. Buzan et al., Atmos. Meas. Tech. 9, 1095-1111 (2016).
    ! The surface mixing ratio extends higher in statosphere for latitudes near the equator.
    CH4alt = tanh((fPressure/std_pressure_sl)/(0.01+0.09*sin(Pi*lat/180.0)**2))**0.5    
    !
    ! New methane temporal variation, 31July2018. Data from http://www.methanelevels.org/ (Years 1983->2017 are NOOA data):    
    fYear = fu_year(now)
    if (fYear > 2019.0) then !Old fit which MIGHT be a reasonable extrapolation in the future!?!? 
       cCH4 = (4.09e-5 / 46.1) * (0.83 + 1.5e-3*(fYear-1800) + 0.012 * (fYear-1930) / (1.+exp((1920-fYear)/50.)))
    elseif (fYear > 2006.0) then  !linear fit for years 2006->2017
       cCH4 = (6.668006993*fYear-11603.725)*1e-9
    elseif (fYear > 1980.0) then  !This region between 1980->2006 is difficult to fit, but the following is a reasonable estimate.
       cCH4 = (1491.64+283.0*sin((fYear-1980)*Pi/52.0)**0.42)*1e-9
    elseif (fYear > 1900.0) then  !fit for years 1900->1980.
       cCH4 = exp(6.06038980e-07*fYear**3-3.48031329e-03*fYear**2+6.66681891*fYear-4253.08570)*1e-9  
    elseif (fYear > 1750.0) then  !fit for years 1750->1900.
       cCH4 = exp(4.13844474e-08*fYear**3-2.20634143e-04*fYear**2+0.393026442*fYear-227.357323)*1e-9  
    else !Take the value 694 ppb at 1750 for earlier years. 
       cCH4 = 0.694e-6
    end if
    !Future CMIP6 SSP scenarios for 2015->
    !SSP scenarios are set after the standard VMRs to make sure that VMRs are correctly
    !set for years before 2015 in cases were SSP scanario is set in control file. 
    !Fitting the VMR's form the CESM meteo using the values at July 1st of each year. 
    !NOTE: Fits are only reasonable up to year 2100!
    select case (rules%SSP_scenario)
    case (126)
       if (fYear > 2030.96) then
          cCH4 = 1e-9*(fYear-2531.4470)*(-1.121980e-04*fYear**2+4.805063e-01*fYear-516.70428)
       elseif (fYear > 2015.0) then
          cCH4 = 1e-9*(fYear-1994.5813)*(5.226406e-02*fYear**2-213.9618*fYear+219018.796)
       end if
    case (245)
       if (fYear > 2064.0) then
          cCH4 = 0.07661546e-9*((fYear-2183.4402)*(fYear-2065.0686))+1.900e-6
       elseif (fYear > 2045.15) then
          cCH4 = -0.17979529e-9*((fYear-2141.859)*(fYear-1927.600))
       elseif (fYear > 2015.0) then
          cCH4 = -0.27385343e-9*((fYear-2129.231)*(fYear-1956.383))
       end if
    case (370)
       if (fYear > 2015.0) then
          cCH4 = 18.36646e-9*(fYear-1915.9262)
       end if
    case default
       !Use the standard profiles already set above.
    end select
    !END: Future SSP scenario selection    

    cCH4 = cCH4*CH4alt !Apply the altitude profile
    !Make some difference between North and South hemispheres (recent decades the max difference is about 140 ppb, about 8 percent):
    cCH4 = cCH4*(1.0+0.04*sin(Pi*lat/180.0))
    !Convert from mixing ratio -> molecules/cm3
    cCH4 = cCH4 * fPressure / (tempr * gas_constant_uni) !mixing ratio -> mole/m3
    cCH4 = cCH4 * mol2molec                              !mole/m3 -> molec/cm3 (needed for kpp)

    !Carbon dioxide, CO2:
    !The following fits are taken yearly averaged values from NASA and NOOA web-pages:
    !Volume mixing ratio in ppm
    if (fYear > 1958.5) then !Using the fit for years 1950 to 2017.
       !A reasonable extrapolation estimate up to 2050 if we compare the NASA 2 Degree C Scenario 
       cCO2 = 0.013462512*(fYear-1988.7312)*(fYear-1873.6165)+350.0
       cCO2 = min(cCO2,1000.0) !Limit to 1000 ppm
    elseif (fYear > 1939.525) then  !fit for years 1940 to 1960.
       cCO2 = 0.027739160*(fYear-1957.8590)*(fYear-1932.2721)+315.0
    elseif (fYear > 1850.0) then  !fit for years 1850->1940.
       cCO2=0.0015308339*(fYear-1910.8875)*(fYear-1681.4547)+300.0
    else !Take the value 284.29 ppm at 1850 for earlier years. 
       cCO2 = 284.29
    end if
    !Future CMIP6 SSP scenarios for 2015->
    !SSP scenarios are set after the standard VMRs to make sure that VMRs are correctly
    !set for years before 2015 in cases were SSP scanario is set in control file. 
    !Fitting the VMR's form the CESM meteo using the values at July 1st of each year. 
    !NOTE: Fits are only reasonable up to year 2100!
    select case (rules%SSP_scenario)
    case (126)
       if (fYear > 2015.0) then
          !cCO2 = (fYear-1932.166).*(fYear-1863.704)*(1.10735e-06*fYear**2-4.797979e-03*fYear+5.20357166)
          cCO2 = 1.1017750e-06*((fYear-2144.0539)*(fYear-1832.1762)*(fYear-2133.5526)*(fYear-2018.9524))+410.
       end if
    case (245)
       if (fYear > 2015.0) then
          cCO2 = -3.2344977e-04*((fYear-2137.6423)*(fYear-2048.2138)*(fYear-1939.3630))+500.
       end if
    case (370)
       if (fYear > 2015.0) then
          cCO2 = 0.029385*((fYear-2004.005)*(fYear-1926.232))+370.
       end if
    case default
       !Use the standard profiles already set above.
    end select
    !END: Future SSP scenario selection
    cCO2 = cCO2*1e-6 !since the above values are in ppm
    cCO2 = cCO2*mol2molec*fPressure / (tempr * gas_constant_uni)
    !END: Carbon dioxide, CO2:

    cAir = fPressure / (tempr * gas_constant_uni) * mol2molec
    cH2 = 5.0e-07 * cAir
    cO2 = 0.2095 * cAir
    cH2O = metdat(ind_spec_hum) * fMixing_ratio_2_cnc * molecular_weight_air / molecular_weight_water
    cH2O = cH2O * mol2molec ! to molec/cm3
    
    !Next are specific to SOA only:
    ! Branching ratio for SOA formation reactions for low and hi NOx cases
    if (vSp(iXO2) .eps. 0.0) then
      SOA_b = 1.0 
    else
      SOA_b = vSp(iNO)* 2.6* EXP(365.0/tempr) / &
            & (vSp(iNO)* 2.6* EXP(365.0/tempr) +  &
            &  vSp(iXO2)*6.8E-2 + &
            &  vSp(iHO2)*7.737e-2 * EXP(-1300.0/tempr))
    endif
    !END: Next are specific to SOA only.

    if (.not. present(gpu_icell)) &   ! the GPU computes the rates itself
    call set_rates_cbm5_SOA(photo, tempr, cAir, fPressure, cH2O&
                             &, SOA_b, rules%ASOA_aging, rules%BSOA_aging, rules%IVOC_aging, rules%ifMTprods&
    !                         &, rules%MCF_factor&
                             &)

! Check which argumets are needed, use named arguments to avoid mismatches. For cbm4_SOA remove H2 and CO2 species.
    !call set_fixed_cbm5_SOA(cnc_h2o=cH2O, cnc_o2=cO2, cnc_m=cAir, cnc_ch4=cCH4, cnc_h2=cH2, cnc_co2=cCO2) !NOTE: Arguments specific to cbm42_strato/strato_SOA!  
    call set_fixed_cbm5_SOA(cnc_h2o=cH2O, cnc_o2=cO2, cnc_m=cAir, cnc_ch4=cCH4, cnc_h2=cH2) !NOTE: Arguments specific to cbm5_SOA!  
    !call set_fixed_cbm4_SOA(cnc_h2o=cH2O, cnc_o2=cO2, cnc_m=cAir, cnc_ch4=cCH4) !NOTE: Arguments specific to cbm4_SOA! 

    vSp(:) = vSp(:) * mol2molec
!    garbage(1:num_species_cbm5_SOA) = garbage(1:num_species_cbm5_SOA)*mol2molec
    garbage_local = 0.0

    if (present(gpu_icell)) then
      g_conc(gpu_icell, 1:num_species_cbm5_SOA) = vSp(1:num_species_cbm5_SOA)
      g_fix(gpu_icell, 1:num_fixed_cbm5_SOA) = fix(1:num_fixed_cbm5_SOA)
      g_met(gpu_icell, 1) = tempr
      g_met(gpu_icell, 2) = cAir
      g_met(gpu_icell, 3) = fPressure
      g_met(gpu_icell, 4) = cH2O
      g_met(gpu_icell, 5) = SOA_b
      call pack_photo(gpu_icell, photo)
      g_hst(gpu_icell) = kpp_rcntrl(3)
      g_vol(gpu_icell) = gpu_vol
      vSp(:) = vSp(:) / mol2molec    ! as after the integration (pass 2 replaces 1:num_species)
      return
    endif
    if (cb5_dump_now) then
      vSp_dump_in = vSp(1:num_species_cbm5_SOA)
      h_dump_in = kpp_rcntrl(3)
    endif

    call rosenbrock(num_species_cbm5_SOA, vSp(1:num_species_cbm5_SOA), &
                  & 0.0_precision_cbm5_SOA, real(timestep_sec, precision_cbm5_SOA),&
                  & rules%kpp_atol, rules%kpp_rtol, garbage_local, &
!                  & rules%kpp_atol, rules%kpp_rtol, garbage(1:num_species_cbm5_SOA), &
		  & kpp_rcntrl, rules%kpp_icntrl, &
                  & rstatus, istatus, ierr) ! , rc, fix)
      

    if (cb5_dump_now) then
      !$OMP CRITICAL (cb5_dump)
      if (.not. cb5_dump_header) then
        write(cb5_dump_unit) int(z'CB5D',4), int(num_species_cbm5_SOA,4), int(num_fixed_cbm5_SOA,4), &
                           & int(num_react_cbm5_SOA,4), int(size(photo),4)
        write(cb5_dump_unit) real(rules%kpp_atol,4), real(rules%kpp_rtol,4), real(kpp_rcntrl(1),4), &
                           & rules%ASOA_aging, rules%BSOA_aging, rules%IVOC_aging, rules%ifMTprods
        cb5_dump_header = .true.
      endif
      write(cb5_dump_unit) tempr, fPressure, cAir, cH2O, SOA_b, timestep_sec, h_dump_in, zenith_cos, lat, &
                         & real(photo,4), real(fix,4), real(vSp_dump_in,4), real(rconst,4), &
                         & real(vSp(1:num_species_cbm5_SOA),4), real(garbage_local,4), real(rstatus(3),4), &
                         & real(ierr,4), real(istatus(1:8),4)
      !$OMP END CRITICAL (cb5_dump)
    endif

    ! The negativity limits as of 22.6.2009:
    ! < -1e-7 -> error
    ! < -1e-8 -> warning, add to garbage
    ! < -1e-9 -> to garbage
    ! < -1e-11 -> neglect

    vSp(:) = vSp(:) / mol2molec
    garbage_local(:) = garbage_local(:) / mol2molec

    do i = 1, num_species_cbm5_SOA

!      if(garbage_local(i) < 0.0)then
!        iCount = iCount + 1
!        if(mod(iCount,100) == 0) call msg('After Rosenbrock garbage_local <0. Species:' + &
!                                        & fu_str(species_cbm5_SOA(i)) + ', count, value =' + &
!                                        & fu_str(iCount), i, garbage_local(i))
!        !  garbage_local(i) = 0.
!      endif
      
!!$ if (isnan(vsp(i))) call msg('nan in cocktail', omp_get_thread_num())
      if (vSp(i) < 0.) then
        if (vSp(i) > -1e-11) then
          call msg('Concentration between -1e-11 and 0.0 after chemistry'+ &
                 & fu_str(species_cbm5_SOA(i)),vSp(i))
        else if (vSp(i) > -1e-9) then
          call msg('Concentration between -1e-9 and -1e-11 after chemistry'+ &
                 & fu_str(species_cbm5_SOA(i)),vSp(i))
        else if (vSp(i) > -1e-8) then
          call msg_warning('Concentration between -1e-8 and -1e-9 after chemistry, species:' + &
                         & fu_str(species_cbm5_SOA(i)) + '_' + fu_str(vSp(i)), &
                         & 'transform_cbm5_SOA')
          !do jTmp = 1, num_species_cbm5_SOA
          !  call msg('Concentration for:' + fu_str(species_cbm5_SOA(jTmp)), vSp(jTmp))
          !enddo
        else
          call msg_warning('Something somewhere went terribly wrong...(iSp,vSp)'+ &
                         & fu_str(species_cbm5_SOA(i)) + '_' + fu_str(vSp(i)), &
                         & 'transform_cbm5_SOA')
        end if
        print_it = .true.
        garbage_local(i) = garbage_local(i) + vSp(i)
        vSp(i) = 0.0
        ! Otherwise leave as is - will be trapped later.
      end if
    end do

    !call stop_count(chCounterNm = integration)
    garbage(1:num_species_cbm5_SOA) = garbage(1:num_species_cbm5_SOA) + &
                                        & garbage_local(1:num_species_cbm5_SOA)

    if (ierr < 0)then
      call msg_warning('The integrator had an error:' + fu_str(ierr), 'transf_cbm5_SOA_single_val')
      !do i = 1, num_species_cbm5_SOA
      !  call msg('Concentration for:' + fu_str(species_cbm5_SOA(i)), vSp(i))
      !enddo
      call msg('h_start on entry:', h_start)
      call set_error('The integrator had an error', 'transf_cbm5_SOA_single_val')
      print_it = .true.
      
    endif
    h_start = rstatus(3)
    
  end subroutine transform_cbm5_SOA
  
  !********************************************************************************

  subroutine transform_cbm5_SOA_adj(vSp, tla_point, photo, rules, metdat, timestep_sec, garbage, &
                                   & zenith_cos, lat, now, print_it)

    implicit none
    real(precision_cbm5_SOA), dimension(:), intent(inout) :: vSp
    real, dimension(:), intent(in) :: tla_point ! linearization point
    real(precision_cbm5_SOA), dimension(:), intent(in) :: photo
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules
    real, dimension(:), intent(in) :: metdat
    real, intent(in) :: timestep_sec
    real, dimension(:), intent(inout) :: garbage
    real, intent(in) :: zenith_cos, lat
    type(silja_time), intent(in) :: now
    logical, intent(out) :: print_it

    ! Local variables
    real, dimension(num_species_cbm5_SOA) :: vSp_lin ! linearization point
    real :: tempr, sun, sunD, &
         & fPressure, &
         & fMixing_ratio_2_cnc, &
         & cH2O, cH2, cO2, cCH4, cCO2, fYear, cAir
    integer :: indT, indZ, iSubst, iMode, nSteps, iStep, iHourTmp, jTmp, i
    
    character(len=clen) :: preparation = 'preparation', integration = 'integration'
    ! Moles / m3 -> molecules / cm3
    !
    ! KPP integrator arguments
    !
    integer, dimension(20):: istatus
    real(precision_cbm5_SOA), dimension(20) :: rstatus
    !real, dimension(num_species_cbm5_SOA) :: atol, rtol
    !real, dimension(32) :: cTmp
    integer :: ierr
    !real, dimension(num_react_cbm5_SOA) :: rc
    !real, dimension(num_fixed_cbm5_SOA) :: fix
    
    !!! Restore linearisation point
    vSp_lin(:) = tla_point(1:num_species_cbm5_SOA) * mol2molec
    kpp_rcntrl(3) = max(tla_point(num_species_cbm5_SOA + 1), 0.)
    print_it = .false.
    !----------------------------------	----------------------------------------------
    !
    ! Get temperature from the meteo buffer
    !
    fPressure = metdat(ind_press)
    tempr = metdat(ind_tempr)
    

    fMixing_ratio_2_cnc = fPressure / (gas_constant_uni * tempr)
    
    ! Fixed species' concentrations
    !
    ! Methane:
    !
    ! New altitude profile based on E.M. Buzan et al., Atmos. Meas. Tech. 9, 1095-1111 (2016).
    ! The surface mixing ratio extends higher in statosphere for latitudes near the equator.
    cCH4 = tanh((fPressure/std_pressure_sl)/(0.01+0.09*sin(Pi*lat/180.0)**2))**0.5;    
    !
    ! New methane temporal variation, 31July2018. Data from http://www.methanelevels.org/ (Years 1983->2017 are NOOA data):    
    fYear = fu_year(now)
    if (fYear > 2019.0) then !Old fit which MIGHT be a reasonable extrapolation in the future!?!? 
       cCH4 = cCH4 * (4.09e-5 / 46.1) * (0.83 + 1.5e-3*(fYear-1800) + 0.012 * (fYear-1930) / (1.+exp((1920-fYear)/50.)))
    elseif (fYear > 2006.0) then  !linear fit for years 2006->2017
       cCH4 = cCH4*(6.668006993*fYear-11603.725)*1e-9
    elseif (fYear > 1980.0) then  !This region between 1980->2016 is difficult to fit, but the following is a reasonable estimate.
       cCH4 = cCH4*(1491.64+283.0*sin((fYear-1980)*Pi/52.0)**0.42)*1e-9
    elseif (fYear > 1900.0) then  !fit for years 1900->1980.
       cCH4 = cCH4*exp(6.06038980e-07*fYear**3-3.48031329e-03*fYear**2+6.66681891*fYear-4253.08570)*1e-9  
    elseif (fYear > 1750.0) then  !fit for years 1750->1900.
       cCH4 = cCH4*exp(4.13844474e-08*fYear**3-2.20634143e-04*fYear**2+0.393026442*fYear-227.357323)*1e-9  
    else !Take the value 694 ppb at 1750 for earlier years. 
       cCH4 = cCH4*0.694e-6
    end if
    !Make some difference between North and South hemispheres (recent decades the max difference is about 140 ppb, about 8 percent):
    cCH4 = cCH4*(1.0+0.04*sin(Pi*lat/180.0))
    !Convert from mixing ratio -> molecules/cm3
    cCH4 = cCH4 * fPressure / (tempr * gas_constant_uni) !mixing ratio -> mole/m3
    cCH4 = cCH4 * mol2molec                              !mole/m3 -> molec/cm3 (needed for kpp)

    !Carbon dioxide, CO2:
    !The following fits are taken yearly averaged values from NASA and NOOA web-pages:
    !Volume mixing ratio in ppm
    if (fYear > 1958.5) then !Using the fit for years 1950 to 2017.
       !A reasonable extrapolation estimate up to 2050 if we compare the NASA 2 Degree C Scenario 
       cCO2 = 0.013462512*(fYear-1988.7312)*(fYear-1873.6165)+350.0
       cCO2 = min(cCO2,500.0) !Limit to 500 ppm
    elseif (fYear > 1939.525) then  !fit for years 1940 to 1960.
       cCO2 = 0.027739160*(fYear-1957.8590)*(fYear-1932.2721)+315.0
    elseif (fYear > 1850.0) then  !fit for years 1850->1940.
       cCO2=0.0015308339*(fYear-1910.8875)*(fYear-1681.4547)+300.0
    else !Take the value 284.29 ppm at 1850 for earlier years. 
       cCO2 = 284.29
    end if
    cCO2 = cCO2*1e-6 !since the above values are in ppm
    cCO2 = cCO2*mol2molec*fPressure / (tempr * gas_constant_uni)
    !END: Carbon dioxide, CO2:

    cAir = fPressure / (tempr * gas_constant_uni) * mol2molec
    cH2 = 5.0e-07 * cAir
    cO2 = 0.2095 * cAir
    cH2O = metdat(ind_spec_hum) * fMixing_ratio_2_cnc * molecular_weight_air / molecular_weight_water
    cH2O = cH2O * mol2molec ! to molec/cm3

    call set_rates_cbm5_SOA(photo, tempr, cAir, fPressure, cH2O&
                             &, soa_b=0.0, ASOA_aging=rules%ASOA_aging, BSOA_aging=rules%BSOA_aging&
                             &, IVOC_aging=rules%IVOC_aging, ifMTprods=rules%ifMTprods&
    !                         &, MCF_factor=rules%MCF_factor&
                             &)
    ! Check which arguments are needed, use named arguments to avoid mismatches. For cbm4_SOA remove H2 and CO2 species.
    !call set_fixed_cbm5_SOA(cnc_h2o=cH2O, cnc_o2=cO2, cnc_m=cAir, cnc_ch4=cCH4, cnc_h2=cH2, cnc_co2=cCO2) !NOTE: Arguments specific to cbm42_strato/strato_SOA!
    call set_fixed_cbm5_SOA(cnc_h2o=cH2O, cnc_o2=cO2, cnc_m=cAir, cnc_ch4=cCH4, cnc_h2=cH2) !NOTE: Arguments specific to cbm5_SOA!
    !call set_fixed_cbm4_SOA(cnc_h2o=cH2O, cnc_o2=cO2, cnc_m=cAir, cnc_ch4=cCH4) !NOTE: Arguments specific to cbm4_SOA!
    
    ! One could consider scaling also the perturbations for better numerics, but there
    ! seems to be no practical benefit.

    !call set_error('Adjoint not available', 'transform_cbm5_SOA')
    call rosenbrockAdj(vSp_lin(1:num_species_cbm5_SOA), 1, & 
                     & vSp(1:num_species_cbm5_SOA), &
                     & 0.0_precision_cbm5_SOA, -real(timestep_sec, precision_cbm5_SOA), &
                     & rules%kpp_atol, rules%kpp_rtol, & 
                     & rules%kpp_atol, rules%kpp_rtol, kpp_rcntrl, &
                     & rules%kpp_icntrl, rstatus, istatus, ierr) ! , rc, fix)
    if (ierr < 0) then
      call msg('ierr', ierr)
      call set_error('The integrator had an error', 'transf_cbm5_SOA_adj')
      print_it = .true.
    end if
    
  end subroutine transform_cbm5_SOA_adj
  
  !************************************************************************************

  ! Functions for correcting photolysis rates based on cloud cover, from RADM (Chang et
  ! al., 1987). The functions require a value for the cloud transmissivity; I have used
  ! 0.5 as representative for mid-level clouds; Savijarvi's lecture notes give a range of
  ! 0.2 (covective or low-level clouds) to 0.8 (high-level clouds). The transmissivity
  ! could be evaluated from LWP; a formula supposedly used in some HIRLAM version is
  ! T = 40 * (0.5 + m) / (LWP + 40 * (0.5+m)) 
  ! where m is zenith angle cosine and LWP is in g/m2. The Chang paper gives another formula.
  ! 
  ! Different functions are for below, within and above clouds.  To use, consider for
  ! example: 
  ! call set_rates_cbm4(tempr, fPressure, sun, fu_cloudcorr_below(fCloudCover, 0.5, sun))

  real function fu_cloudcorr_below(cloud_fract, cloud_trans, zenith_cos) result(jscale)
    implicit none
    real, intent(in) :: cloud_fract
    real, intent(in) :: cloud_trans ! cloud transmittance, 0...1
    real, intent(in) :: zenith_cos
    
    real :: fcld

    fcld = 1.6 * cloud_trans * zenith_cos
    jscale = 1.0 + cloud_fract * (fcld - 1.0)

  end function fu_cloudcorr_below

  real function fu_cloudcorr_incld(cloud_fract, cloud_trans, zenith_cos) result(jscale)
    implicit none
    real, intent(in) :: cloud_fract
    real, intent(in) :: cloud_trans ! cloud transmittance, 0...1
    real, intent(in) :: zenith_cos
    
    real :: fcld

    fcld = 1.4 * zenith_cos
    jscale = 1.0 + cloud_fract * (fcld - 1.0)

  end function fu_cloudcorr_incld

  real function fu_cloudcorr_above(cloud_fract, cloud_trans, zenith_cos) result(jscale)
    implicit none
    real, intent(in) :: cloud_fract
    real, intent(in) :: cloud_trans ! cloud transmittance, 0...1
    real, intent(in) :: zenith_cos
    
    real :: fcld
    real, parameter :: alpha = 0.7 ! for ozone

    fcld = 1.0 + alpha*(1.0 - cloud_trans) * zenith_cos
    jscale = 1.0 + cloud_fract * (fcld - 1.0)

  end function fu_cloudcorr_above


  !********************************************************************************

  
  function fu_lifetime_cbm5_SOA(rules) result(lifetime)
    !
    ! A typical life time due to degradation and deposition for SOx materials
    ! So far, whatever the species are, we set the "typical" lifetime to be two days
    !
    implicit none

    type(silja_interval) :: lifetime
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules

    lifetime = one_day * 2.0

  end function fu_lifetime_cbm5_SOA

  logical function fu_if_specific_deposition_cbm5_SOA(rules_cbm5_SOA) result(if_specific)
    implicit none
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules_cbm5_SOA
    if_specific = .false.     ! no specific deposition whatsoever
  end function fu_if_specific_deposition_cbm5_SOA

  !************************************************************************************

  integer function fu_tla_size_cbm5_SOA(rules) result(n)
    implicit none
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules
    
    n = num_species_cbm5_SOA + 1 !!! FIXME TODO
    
  end function fu_tla_size_cbm5_SOA


  subroutine cb5_gpu_col_params(nPhoto, slots, ii, m2m)
    ! GPU column chemistry: LUT reaction index of each GPU photolysis slot (pack_photo applied to the
    ! identity), (iNO, iXO2, iHO2) 1-based, mol2molec
    implicit none
    integer, intent(in) :: nPhoto
    integer, dimension(:), intent(out) :: slots, ii
    real, intent(out) :: m2m
    real(precision_cbm5_SOA), dimension(nPhoto) :: photo
    real, dimension(gpu_nphoto_expected) :: keep
    integer :: i
    do i = 1, nPhoto
      photo(i) = real(i, precision_cbm5_SOA)
    end do
    keep(:) = g_photo(1, 1:gpu_nphoto_expected)
    call pack_photo(1, photo)
    slots(1:gpu_nphoto_expected) = nint(g_photo(1, 1:gpu_nphoto_expected))
    g_photo(1, 1:gpu_nphoto_expected) = keep(:)
    ii(1:3) = (/iNO, iXO2, iHO2/)
    m2m = mol2molec
  end subroutine cb5_gpu_col_params

  real function fu_cb5_ch4_base(rules, now) result(cCH4)
    ! The CH4 mixing ratio of transform_cbm5_SOA before the altitude/latitude factors
    implicit none
    type(Tchem_rules_cbm5_SOA), intent(in) :: rules
    type(silja_time), intent(in) :: now
    real :: fYear
    fYear = fu_year(now)
    if (fYear > 2019.0) then
       cCH4 = (4.09e-5 / 46.1) * (0.83 + 1.5e-3*(fYear-1800) + 0.012 * (fYear-1930) / (1.+exp((1920-fYear)/50.)))
    elseif (fYear > 2006.0) then
       cCH4 = (6.668006993*fYear-11603.725)*1e-9
    elseif (fYear > 1980.0) then
       cCH4 = (1491.64+283.0*sin((fYear-1980)*Pi/52.0)**0.42)*1e-9
    elseif (fYear > 1900.0) then
       cCH4 = exp(6.06038980e-07*fYear**3-3.48031329e-03*fYear**2+6.66681891*fYear-4253.08570)*1e-9
    elseif (fYear > 1750.0) then
       cCH4 = exp(4.13844474e-08*fYear**3-2.20634143e-04*fYear**2+0.393026442*fYear-227.357323)*1e-9
    else
       cCH4 = 0.694e-6
    end if
    select case (rules%SSP_scenario)
    case (126)
       if (fYear > 2030.96) then
          cCH4 = 1e-9*(fYear-2531.4470)*(-1.121980e-04*fYear**2+4.805063e-01*fYear-516.70428)
       elseif (fYear > 2015.0) then
          cCH4 = 1e-9*(fYear-1994.5813)*(5.226406e-02*fYear**2-213.9618*fYear+219018.796)
       end if
    case (245)
       if (fYear > 2064.0) then
          cCH4 = 0.07661546e-9*((fYear-2183.4402)*(fYear-2065.0686))+1.900e-6
       elseif (fYear > 2045.15) then
          cCH4 = -0.17979529e-9*((fYear-2141.859)*(fYear-1927.600))
       elseif (fYear > 2015.0) then
          cCH4 = -0.27385343e-9*((fYear-2129.231)*(fYear-1956.383))
       end if
    case (370)
       if (fYear > 2015.0) then
          cCH4 = 18.36646e-9*(fYear-1915.9262)
       end if
    case default
    end select
  end function fu_cb5_ch4_base


  subroutine cb5_gpu_pinned(conc, fix, met, photo, hst, vol, gsum)
    ! The pinned host arrays of the solver (GPU column chemistry check mode)
    implicit none
    real(c_float), pointer :: conc(:,:), fix(:,:), met(:,:), photo(:,:), hst(:), vol(:)
    real(c_double), pointer :: gsum(:)
    conc => g_conc
    fix => g_fix
    met => g_met
    photo => g_photo
    hst => g_hst
    vol => g_vol
    gsum => g_gsum
  end subroutine cb5_gpu_pinned

  function fu_cb5_transport_handle() result(h)
    implicit none
    type(c_ptr) :: h
    h = gpu_hs_transport
  end function fu_cb5_transport_handle

END MODULE chem_dep_cbm5_SOA

