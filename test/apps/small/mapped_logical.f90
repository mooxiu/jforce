! A logical that is mapped explicitly (CloverLeaf, PdV)
program mapped_logical
  implicit none
  double precision :: x(12), a(12)
  logical :: predict
  integer :: i, n
  x = [(i*1.5d0, i = 1, 12)]
  do n = 1, 2
    predict = n == 1
!$omp target teams distribute parallel do map(to: x, predict) map(from: a)
    do i = 1, 12
      if (predict) then
        a(i) = x(i) + 1
      else
        a(i) = 2*x(i)
      end if
    end do
    print '(6f10.3)', a
  end do
end program
