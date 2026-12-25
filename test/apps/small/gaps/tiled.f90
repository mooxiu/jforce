! Tiled loops with min() bounds (PRK, stencil and transpose)
program tiled
  implicit none
  integer, parameter :: n = 10, nb = 4
  double precision :: a(n,n), b(n,n)
  integer :: i, j, it, jt
  do j = 1, n
    do i = 1, n
      a(i,j) = i + 10*j
    end do
  end do
!$omp target teams distribute collapse(2)
  do jt = 1, n, nb
    do it = 1, n, nb
!$omp parallel do collapse(2)
      do j = jt, min(n, jt+nb-1)
        do i = it, min(n, it+nb-1)
          b(j,i) = a(i,j)
        end do
      end do
    end do
  end do
  print '(10f8.2)', b
end program
