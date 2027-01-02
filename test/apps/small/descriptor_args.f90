! Arrays passed by descriptor: allocatable and pointer arrays of a module and an
! assumed-shape argument, with lower bounds that are not 1, size() and
! ubound(), and a second shape for the same kernels.
module fields
  double precision, allocatable :: a(:,:)
  double precision, pointer :: p(:,:)
end module
program descriptor_args
  use fields
  implicit none
  double precision, allocatable, target :: x(:,:), y(:,:)
  integer :: i, j, n
  double precision :: s
  do n = 5, 6
    allocate(a(0:n,-1:3), x(n,4), y(n,4))
    a = 1.5d0; x = 2; y = 3; s = 0
!$omp target enter data map(to: a)
    p => x
    call add(n)
    p => y
    call add(n)
!$omp target teams distribute parallel do collapse(2) reduction(+:s)
    do j = 1, 3
      do i = 1, n
        s = s + a(i,j)
      end do
    end do
    call shifted(x, n)
!$omp target exit data map(from: a)
    print '(4f14.6)', s, a, x, y
    deallocate(a, x, y)
  end do
contains
  subroutine add(n)
    integer, intent(in) :: n
    integer :: i, j
!$omp target teams distribute parallel do collapse(2)
    do j = 1, 3
      do i = 1, n
        a(i,j) = a(i,j)*0.5d0 + p(i,j) + size(p,1) + ubound(a,2) + lbound(a,1) + 100*i + 10*j
        p(i,j) = p(i,j) + a(i,j)
      end do
    end do
  end subroutine
  subroutine shifted(x, n)
    integer, intent(in) :: n
    double precision, intent(inout) :: x(:,2:)
    integer :: i
!$omp target teams distribute parallel do
    do i = 1, n
      x(i,2) = x(i,2) + i
      x(i,ubound(x,2)) = x(i,3) - i
    end do
  end subroutine
end program
