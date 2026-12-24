! `target update` of a part of an array that is on the device
program update_section
  implicit none
  double precision :: a(12), c(100,8)
  integer :: i, j
  a = [(dble(i), i = 1, 12)]
!$omp target data map(tofrom: a)
!$omp target teams distribute parallel do
  do i = 1, 12
    a(i) = 2*a(i)
  end do
!$omp target update from(a(3:5))
  print '(6f12.4)', a(3:5)
  a(7:8) = 100
!$omp target update to(a(7:8))
!$omp target teams distribute parallel do
  do i = 1, 12
    a(i) = a(i) + 1
  end do
!$omp end target data
  print '(6f12.4)', a

  ! The kernels see one column, the update names a part of it.
  c = 1
!$omp target data map(tofrom: c)
  do j = 1, 8
    call twice(c(1,j))
  end do
!$omp target update from(c(50:100,3))
!$omp target update from(c(:,5:6))
  print '(6f12.4)', sum(c(50:100,3)), sum(c(:,5)), sum(c(:,6))
  c(:,4) = 7
!$omp target update to(c(:,4))
  c(1:10,5) = 9
!$omp target update to(c(1:10,5))
  do j = 1, 8
    call twice(c(1,j))
  end do
!$omp end target data
  print '(6f12.4)', sum(c, 1), c(10,5), c(11,5)
contains
  subroutine twice(x)
    double precision :: x(100)
    integer :: i
!$omp target teams distribute parallel do map(tofrom: x)
    do i = 1, 100
      x(i) = 2*x(i)
    end do
  end subroutine
end program
