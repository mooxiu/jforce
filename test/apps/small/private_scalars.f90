! omp parallel and omp do as separate directives: the variable of the
! sequential loop i, and v and w, are private at parallel (CloverLeaf).
program private_scalars
  implicit none
  double precision :: x(8,6), a(8,6), b(8,6), v, w
  integer :: i, j
  do j = 1, 6
    do i = 1, 8
      x(i,j) = i + 10*j
    end do
  end do
  a = 0; b = 0
!$omp target map(to: x) map(from: a) map(tofrom: b)
!$omp parallel private(w)
!$omp do private(v)
  do j = 1, 6
    do i = 1, 8
      v = 1/x(i,j)
      w = 2*x(i,j)
      a(i,j) = v*v + w
    end do
  end do
!$omp end do
!$omp end parallel
!$omp end target
!$omp target map(to: x) map(tofrom: a, b)
!$omp parallel
!$omp do private(w)
  do j = 2, 5
    w = 0
    do i = 1, 8
      w = w + x(i,j)
    end do
    b(3,j) = w
    do i = 4, 7
      b(i,j) = x(i-1,j) - x(i,j+1)
    end do
  end do
!$omp end do
!$omp do
  do j = 1, 6
    do i = 1, 8
      a(i,j) = a(i,j) + b(i,j)
    end do
  end do
!$omp end do
!$omp end parallel
!$omp end target
  print '(8f12.6)', a, b
end program
