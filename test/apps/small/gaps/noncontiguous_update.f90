! flang transfers a(5:10,2:3) as one contiguous range of 12 elements that
! starts at a(5,2); a(5:10,3) is not updated. The error is in flang.
program noncontiguous_update
  implicit none
  double precision :: a(10,4)
  integer :: i, j
  a = 1
!$omp target data map(to: a)
!$omp target teams distribute parallel do collapse(2)
  do j = 1, 4
    do i = 1, 10
      a(i,j) = 2
    end do
  end do
!$omp target update from(a(5:10,2:3))
!$omp end target data
  print '(10f6.2)', a(5:10,2:3)
end program
