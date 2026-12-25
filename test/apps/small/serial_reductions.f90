! Reductions with a sequential inner loop: a minimum with an if (CloverLeaf,
! calc_dt), several sums with a nested sum (field_summary), and an index that
! depends on the data (advec_cell).
program serial_reductions
  implicit none
  double precision :: x(0:9,0:7), y(8,6), f(8,6), m, s1, s2, v
  integer :: i, j, ii, jj, donor
  do j = 0, 7
    do i = 0, 9
      x(i,j) = sin(i*1.3d0 + j*j)
    end do
  end do
  m = 1d30; s1 = 0; s2 = 0
!$omp target map(to: x) map(from: f, y)
!$omp parallel
!$omp do private(donor)
  do j = 1, 6
    do i = 1, 8
      if (x(i,j) > 0) then
        donor = i - 1
      else
        donor = min(i + 1, 8)
      end if
      y(i,j) = x(i,j)
      f(i,j) = x(donor,j) * 2
    end do
  end do
!$omp end do
!$omp end parallel
!$omp end target
!$omp target map(to: x) map(tofrom: m)
!$omp parallel
!$omp do reduction(min: m)
  do j = 1, 6
    do i = 1, 8
      if (x(i,j) < m) m = x(i,j)
    end do
  end do
!$omp end do
!$omp end parallel
!$omp end target
!$omp target map(to: x) map(tofrom: s1, s2)
!$omp parallel
!$omp do private(v) reduction(+: s1, s2)
  do j = 1, 6
    do i = 1, 8
      v = 0
      do jj = j, j + 1
        do ii = i, i + 1
          v = v + 0.25d0*x(ii,jj)**2
        end do
      end do
      s1 = s1 + x(i,j)
      s2 = s2 + x(i,j)*v
    end do
  end do
!$omp end do
!$omp end parallel
!$omp end target
  print '(8f10.5)', y, f
  print '(3f12.6)', m, s1, s2
end program
