! One loop variable in two dimensions of a store
program diagonal_store
  implicit none
  integer, parameter :: n = 5
  double precision :: a(n,n), g(2*n,n)
  integer :: i, j
  a = 7
!$omp target teams distribute parallel do
  do i = 1, n
    a(i,i) = i
  end do
  print '(5f10.3)', a
  g = 0
!$omp target teams distribute parallel do collapse(2)
  do j = 1, n
    do i = 1, n
      g(i+j,j) = 10*i + j
    end do
  end do
  print '(10f8.2)', g
end program
