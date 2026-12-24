! The same for an allocatable array of a module
module fields
  double precision, allocatable :: a(:)
end module
program module_allocatable
  use fields
  implicit none
  integer :: i
  allocate(a(10))
  a = 1
!$omp target teams distribute parallel do
  do i = 1, 10
    a(i) = a(i) + i
  end do
  print '(5f10.3)', a
end program
