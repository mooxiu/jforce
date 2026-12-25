! Asynchronous target regions, ordered by `depend` (miniWeather)
program target_nowait
  implicit none
  double precision :: a(8), b(8)
  integer :: i, async
  a = 0
  b = 0
!$omp target data map(tofrom: a, b)
!$omp target teams distribute parallel do depend(inout: async) nowait
  do i = 1, 8
    a(i) = i
  end do
!$omp target teams distribute parallel do depend(inout: async) nowait
  do i = 1, 8
    b(i) = 2*a(i)
  end do
!$omp taskwait
!$omp end target data
  print '(8f8.2)', a, b
end program
