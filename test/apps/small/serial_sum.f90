! The operator of Nekbone: a parallel nest with a serial sum inside
program serial_sum
  implicit none
  integer, parameter :: n = 4, ne = 3
  double precision :: d(n,n), u(n,n,n,ne), w(n,n,n,ne), wr, ws, wt
  integer :: i, j, k, l, e
  do j = 1, n
    do i = 1, n
      d(i,j) = i + 0.1d0*j
      do k = 1, n
        do e = 1, ne
          u(i,j,k,e) = i + 2*j + 3*k + 0.5d0*e
        end do
      end do
    end do
  end do
  w = 0
!$omp target teams distribute parallel do collapse(4) private(wr,ws,wt,l)
  do e = 1, ne
    do k = 1, n
      do j = 1, n
        do i = 1, n
          wr = 0; ws = 0; wt = 0
          do l = 1, n
            wr = wr + d(i,l)*u(l,j,k,e)
            ws = ws + d(j,l)*u(i,l,k,e)
            wt = wt + d(k,l)*u(i,j,l,e)
          end do
          w(i,j,k,e) = wr + 2*ws + 3*wt
        end do
      end do
    end do
  end do
  print '(4f14.6)', w
end program
