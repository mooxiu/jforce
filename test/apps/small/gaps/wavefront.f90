! A dependence between iterations: ordered depend (PRK, p2p)
program wavefront
  implicit none
  double precision :: a(8,8)
  integer :: i, j
  a = 1
!$omp target
!$omp parallel do ordered(2)
  do j = 2, 8
    do i = 2, 8
!$omp ordered depend(sink: j-1,i) depend(sink: j,i-1)
      a(i,j) = a(i-1,j) + a(i,j-1) - a(i-1,j-1) + i
!$omp ordered depend(source)
    end do
  end do
!$omp end target
  print '(8f8.2)', a
end program
