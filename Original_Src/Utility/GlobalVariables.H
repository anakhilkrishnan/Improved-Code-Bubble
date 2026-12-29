#ifndef _Global_Variables_H_
#define _Global_Variables_H_

namespace mycode
{   
    // 10/04/2023
    // Flags to write Data.dat and log file
    // These will be edited in incFSI.H by reading from inputs
    inline int WriteDataInt = 10;
    inline int WriteLogInt = 1;
    inline bool WriteLog = true;

    // if Iter % WriteLogInt == 0
    inline bool WriteLogNow = false;

} // namespace mycode


#endif