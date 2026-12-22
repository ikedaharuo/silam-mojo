! Re-run SILAM's own KPP Rosenbrock (cbm5_SOA) on a solver dump, with the dumped RCONST/FIX.
! Used to measure CPU-vs-CPU sensitivity to compiler flags. usage: kpp_ref dump.bin out.bin
program kpp_ref
  use cbm5_SOA_Parameters
  use cbm5_SOA_Global
  use cbm5_SOA_Integrator
  implicit none
  integer(4) :: hdr(5), nv, nf, nr, np
  real(4), allocatable :: atol(:), rtol(:), rec(:), vin(:), vout(:), garb(:)
  real(4) :: misc(5), hmin
  integer :: icntrl(20), istatus(20), ierr, ncell, i, recl, off, uin, uout
  real(sp) :: rcntrl(20), rstatus(20)
  integer(8) :: fsize
  character(len=512) :: fin, fout
  call get_command_argument(1, fin); call get_command_argument(2, fout)
  open(newunit=uin, file=trim(fin), access='stream', form='unformatted', status='old')
  inquire(unit=uin, size=fsize)
  read(uin) hdr
  nv = hdr(2); nf = hdr(3); nr = hdr(4); np = hdr(5)
  allocate(atol(nv), rtol(nv), vin(nv), vout(nv), garb(nv))
  read(uin) atol, rtol, hmin, misc(1:4)
  recl = 9 + np + nf + nv + nr + nv + nv + 2 + 8
  allocate(rec(recl))
  ncell = int((fsize - 20 - 4*(2*nv+5)) / (4*recl))
  icntrl = 0; icntrl(1) = 1
  call init_solver(icntrl, ierr)
  open(newunit=uout, file=trim(fout), access='stream', form='unformatted', status='replace')
  do i = 1, ncell
    read(uin) rec
    off = 9 + np
    fix(1:nf) = rec(off+1:off+nf); off = off + nf
    vin = rec(off+1:off+nv); off = off + nv
    rconst(1:nr) = rec(off+1:off+nr)
    rcntrl = 0.0; rcntrl(1) = hmin
    rcntrl(3) = rec(7)
    garb = 0.0
    call rosenbrock(nv, vin, 0.0_sp, real(rec(6), sp), atol, rtol, garb, rcntrl, icntrl, rstatus, istatus, ierr)
    write(uout) vin, garb, real(rstatus(3),4), real(ierr,4), real(istatus(3),4)
  end do
  close(uout)
  print *, 'cells', ncell
end program
