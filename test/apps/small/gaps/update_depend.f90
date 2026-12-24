! `target update` with `depend` (miniWeather)
program update_depend
  implicit none
  double precision :: a(8)
  integer :: i, async
  a = 0
!$omp target data map(to: a)
!$omp target teams distribute parallel do
  do i = 1, 8
    a(i) = i
  end do
!$omp target update from(a) depend(inout: async) nowait
!$omp taskwait
!$omp end target data
  print '(8f8.2)', a
end program
