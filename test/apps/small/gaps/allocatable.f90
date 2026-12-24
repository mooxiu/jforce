! An allocatable array used directly: flang passes its descriptor.
! Workaround: pass the array to a subroutine with an explicit-shape argument.
program allocatable
  implicit none
  double precision, allocatable :: a(:)
  integer :: i
  allocate(a(10))
  a = 1
!$omp target teams distribute parallel do
  do i = 1, 10
    a(i) = a(i) + i
  end do
  print '(5f10.3)', a
end program
