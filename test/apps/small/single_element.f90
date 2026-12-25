! A target region without a loop
program single_element
  implicit none
  double precision :: v(8,6), r(8,6), f
  integer :: i, j
  do j = 1, 6
    do i = 1, 8
      v(i,j) = i + 10*j; r(i,j) = i*j
    end do
  end do
  f = 0.5d0
!$omp target
  v(3,4) = v(3,4) + f / r(3,4)
!$omp end target
  print '(8f10.4)', v
  i = 2; j = 5
!$omp target
  v(i,j) = v(i,j) + f / r(i,j)
!$omp end target
  print '(8f10.4)', v
end program
