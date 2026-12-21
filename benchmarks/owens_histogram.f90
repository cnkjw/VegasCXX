! SPDX-License-Identifier: GPL-3.0-or-later
! Link to the original vsup.f, tstfrag.f and hist.f. Only the physics is synthetic.
program owens_histogram
    implicit none
    character(1024) :: arg
    double precision, external :: fhist, hi, hie
    double precision :: low, high, ymin, ymax, x(10), w, avg, sd, chi, total
    integer :: bins, icross, body, seed, i, ios, samples
    integer :: ndim, ncall, nprn, itmx, trained
    integer(8) :: started, split, finished, rate
    double precision :: train_seconds, production_seconds
    logical :: plot
    common /bvegas/ ndim, ncall, nprn, itmx
    common /observable1/ low, high, ymin, ymax
    common /observable2/ bins, icross
    common /flag23/ body
    common /plots/ plot
    common /production/ samples, trained

    call get_command_argument(1, arg)
    read(arg, *) seed
    low = 5d0
    high = 100d0
    ymin = -0.8d0
    ymax = 0.8d0
    bins = 38
    icross = 1
    body = 2
    samples = 0
    trained = 0
    train_seconds = 0
    production_seconds = 0
    call histin
    call get_command_argument(2, arg)
    if (command_argument_count() == 2 .and. arg /= 'matched' .and. arg /= 'requested') then
        open(11, file=arg, status='old', action='read')
        plot = .true.
        total = 0d0
        do
            read(11, *, iostat=ios) x(1:4), w
            if (ios < 0) exit
            if (ios > 0) error stop 'bad replay row'
            total = total + w * fhist(x, w)
        end do
        close(11)
    else
        call brm48i(seed, 0, 0)
        if (command_argument_count() == 1) then
            ! Untimed cross-check of the two timed schedules against the original driver.
            call vsup(4, 20000, 3, fhist, avg, sd, chi)
        else
            ! Run the same VEGAS entry points as VSUP, suppressing its diagnostic writes.
            ndim = 4
            nprn = 0
            ncall = 20000
            itmx = 3
            plot = .false.
            call system_clock(started, rate)
            call vegas(1, fhist, avg, sd, chi)
            do i = 1,itmx
                call vegas(3, fhist, avg, sd, chi)
            end do
            call system_clock(split)
            ncall = merge(167042, 200000, arg == 'matched')
            itmx = 6
            plot = .true.
            call vegas(2, fhist, avg, sd, chi)
            do i = 1,itmx
                call vegas(4, fhist, avg, sd, chi)
            end do
            call system_clock(finished)
            train_seconds = dble(split - started) / rate
            production_seconds = dble(finished - split) / rate
        end if
        ! VSUP combines iterations with different weights than FHIST.
        total = sum([(hi(1, i), i=1,bins)]) * (high-low) / bins * (ymax-ymin)
    end if
    print *, 'HISTOGRAM', trained, train_seconds, samples, production_seconds, total
    do i = 1,bins
        print '(4(es25.16e3,1x))', hi(1,i), hi(2,i), hie(1,i), hie(2,i)
    end do
end program

subroutine fragwate(body, x)
    implicit none
    integer :: body, ifrag, ireject, samples, trained
    double precision :: x(10), xmap, variables(11), partons(4,5), rest(7), values(12), factor
    logical :: plot
    common /index/ ifrag
    common /xwate/ xmap, ireject
    common /invar/ variables
    common /parton/ partons, rest
    common /out/ values
    common /plots/ plot
    common /production/ samples, trained

    if (body /= 2) error stop 'expected two-body kinematics'
    if (plot) then
        samples = samples + 1
    else
        trained = trained + 1
    end if
    ireject = 0
    ifrag = 3
    variables(3) = 1d0
    partons(:,3) = [0d0, 5d0 + 95d0 * x(1), 0d0, 0d0]
    ! Undo the single-precision literal in FHIST's icross=1 conversion.
    factor = product(1d0 + x(2:4)) / dble(0.001)
    values = 0d0
    values(1) = (x(1) - 0.49d0) * factor
    values(4) = (x(1) + 1d0) * factor
end subroutine

subroutine vecm(z, p, hadron)
    implicit none
    double precision :: z, p(4), hadron(4)
    hadron = z * p
end subroutine

double precision function rapid(p)
    implicit none
    double precision :: p(4)
    rapid = 0d0
end function

subroutine partwt(body)
    implicit none
    integer :: body
    ! The analytic weights are already in the OUT common block.
end subroutine
