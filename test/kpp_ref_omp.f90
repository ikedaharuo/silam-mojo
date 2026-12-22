! OpenMP timing of SILAM's KPP Rosenbrock (cbm5_SOA) over all cells of a dump (dumped RCONST/FIX).
program kpp_ref_omp
  use cbm5_SOA_Parameters
  use cbm5_SOA_Global
  use cbm5_SOA_Integrator
  use omp_lib
  implicit none
  integer(4) :: hdr(5), nv, nf, nr, np
  real(4), allocatable :: atol(:), rtol(:), recs(:,:), vin(:), garb(:)
  real(4) :: misc(4), hmin
  integer :: icntrl(20), istatus(20), ierr, ncell, i, recl, off, uin, rep
  real(sp) :: rcntrl(20), rstatus(20)
  integer(8) :: fsize
  real(8) :: t0, t1
  character(len=512) :: fin
  call get_command_argument(1, fin)
  open(newunit=uin, file=trim(fin), access='stream', form='unformatted', status='old')
  inquire(unit=uin, size=fsize)
  read(uin) hdr
  nv = hdr(2); nf = hdr(3); nr = hdr(4); np = hdr(5)
  allocate(atol(nv), rtol(nv))
  read(uin) atol, rtol, hmin, misc
  recl = 9 + np + nf + nv + nr + nv + nv + 2 + 8
  ncell = int((fsize - 20 - 4*(2*nv+5)) / (4*recl))
  allocate(recs(recl, ncell)); read(uin) recs
  icntrl = 0; icntrl(1) = 1
  call init_solver(icntrl, ierr)
  do rep = 1, 3
  t0 = omp_get_wtime()
  !$omp parallel do schedule(guided) private(i, off, vin, garb, rcntrl, rstatus, istatus, ierr)
  do i = 1, ncell
    if (.not. allocated(vin)) allocate(vin(nv), garb(nv))
    off = 9 + np
    fix(1:nf) = recs(off+1:off+nf, i); off = off + nf
    vin = recs(off+1:off+nv, i); off = off + nv
    rconst(1:nr) = recs(off+1:off+nr, i)
    rcntrl = 0.0; rcntrl(1) = hmin; rcntrl(3) = recs(7, i)
    garb = 0.0
    call rosenbrock(nv, vin, 0.0_sp, real(recs(6, i), sp), atol, rtol, garb, rcntrl, icntrl, rstatus, istatus, ierr)
  end do
  !$omp end parallel do
  t1 = omp_get_wtime()
  print '(a,i0,a,f8.1,a,f7.3,a)', 'threads ', omp_get_max_threads(), ': ', 1e3*(t1-t0), ' ms, ', 1e6*(t1-t0)/ncell, ' us/cell'
  end do
end program
