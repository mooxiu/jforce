! One kernel uses a column of an array, another one the whole array.
program overlapping_args
  implicit none
  double precision :: a(100,8)
  integer :: r, j
  do r = 1, 2
    a = r
!$omp target enter data map(to: a)
    do j = 1, 8
      call twice(a(1,j))
    end do
!$omp target exit data map(from: a)
    print '(8f10.3)', a(1,:), sum(a)
  end do
  a = 1
!$omp target data map(tofrom: a)
  call add_one(a)
  call twice(a(1,3))
  call add_one(a)
  call twice(a(1,3))
!$omp end target data
  print '(8f10.3)', a(1,:), sum(a)
contains
  subroutine twice(x)
    double precision :: x(100)
    integer :: i
!$omp target teams distribute parallel do map(tofrom: x)
    do i = 1, 100
      x(i) = 2*x(i)
    end do
  end subroutine
  subroutine add_one(x)
    double precision :: x(100,8)
    integer :: i, k
!$omp target teams distribute parallel do collapse(2) map(tofrom: x)
    do k = 1, 8
      do i = 1, 100
        x(i,k) = x(i,k) + 1
      end do
    end do
  end subroutine
end program
