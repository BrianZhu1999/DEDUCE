"""Prepare a private copy of the ICPertFLRW thorn for each Cactus executable."""
import argparse
from pathlib import Path
import shutil


def prepare(source, destination, mode):
    if destination.exists():
        raise FileExistsError(destination)
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("The new thorn directory must be outside the source tree.")
    base = Path(shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git")))
    for name, old, new in [
        ("param.ccl", "SHARES: Time\nUSES REAL dtfac\n\n", ""),
        (
            "schedule.ccl",
            'SCHEDULE ICPertFLRW_DeltaT IN CCTK_BASEGRID BEFORE Time_Initialise\n{\n  LANG: Fortran\n} "Define dtfac"\n\n',
            "",
        ),
        ("src/make.code.defn", " DeltaT.F90", ""),
        ("src/make.code.defps", ", DeltaT.F90.o", ""),
    ]:
        file = base / name
        value = file.read_text()
        assert value.count(old) == 1, name
        file.write_text(value.replace(old, new))
    if mode == "evolution":
        install_reader(base / "src" / "ICCalc.F90")


def install_reader(p):
    s = p.read_text()
    if s.count("  integer :: i,j,k\n") != 1:
        raise ValueError("Unexpected ICPertFLRW declaration")
    s = s.replace(
        "  integer :: i,j,k\n",
        """  integer :: i,j,k, ix,iy,iz,unit,ngrid
      real(8) :: coords(3), origin3(3), delta3(3), fractional(3)
      real(8), allocatable :: frozen(:,:,:,:)
    """,
        1,
    )
    a = s.index("    do k = 1, cctk_lsh(3)")
    b = s.index("  endif  !if you want pflrw", a)
    names = [
        "gxx",
        "gxy",
        "gxz",
        "gyy",
        "gyz",
        "gzz",
        "kxx",
        "kxy",
        "kxz",
        "kyy",
        "kyz",
        "kzz",
        "rho",
        "u1",
        "u2",
        "u3",
    ]
    loop = """    ! Read the physical fundamental cell, and extend it periodically to ghost points.
        open(newunit=unit,file="initial.bin",access="stream",form="unformatted",status="old",action="read")
        read(unit) ngrid
        if (.not. any(ngrid == [16,32,64,128])) then
           call CCTK_ERROR("Unsupported grid size")
        endif
        allocate(frozen(ngrid,ngrid,ngrid,16))
        read(unit) origin3,delta3,frozen
        close(unit)
        if (maxval(abs(1821.0_dp / delta3 - ngrid)) > 1.0e-9_dp) call CCTK_ERROR("Inconsistent grid spacing")
        call CCTK_INFO("Reading frozen periodic ADM and comoving dust primitives from initial.bin")
        do k=1,cctk_lsh(3)
          do j=1,cctk_lsh(2)
            do i=1,cctk_lsh(1)
              coords = [x(i,j,k),y(i,j,k),z(i,j,k)]
              fractional=(coords-origin3)/delta3
              if (maxval(abs(fractional-nint(fractional))) > 1.0e-9_dp) then
                call CCTK_ERROR("Evolution and input lattice nodes do not coincide")
              endif
              ix=1+modulo(nint(fractional(1)),ngrid)
              iy=1+modulo(nint(fractional(2)),ngrid)
              iz=1+modulo(nint(fractional(3)),ngrid)
    """
    for field, name in enumerate(names, 1):
        loop += f"          {name}(i,j,k)=frozen(ix,iy,iz,{field})\n"
    loop += """          alp(i,j,k)=alpL
              dtalp(i,j,k)=dtalpL
              eps(i,j,k)=epsflrw
              prs(i,j,k)=eosw*rho(i,j,k)
    """
    loop += s[s.index("          gdet =") : s.index("          dxgdet =")]
    loop += """          rhodp(i,j,k)=rho(i,j,k)*sqrt(gdet)
            enddo
          enddo
        enddo
        deallocate(frozen)
    """
    p.write_text(s[:a] + loop + s[b:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--mode", choices=("seed", "evolution"), required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.mode)
